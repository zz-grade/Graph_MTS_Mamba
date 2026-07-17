import torch
import torch.nn as nn
import torch.nn.functional as fun



class FreqGraphEncoder(nn.Module):
    """
    Frequency-view graph encoder.

    The paper uses FFT frequency signals as the second view for co-training.
    This module turns an input shaped [B, T, N, D] into frequency-aware graph
    nodes and builds a batched cosine KNN graph.

    node_mode:
      - "frequency": each (sensor, frequency-bin) is a node, output [B, N*F, H].
      - "sensor": pool frequency bins per sensor, output [B, N, H].
      - "time": learn a spectral gate, invert back to time, output [B, T*N, H].
        This is the default and easiest mode to plug into GraphMambaGMN.
    """
    def __init__(
            self,
            signal_length=None,
            pred_length=None,
            num_ts=None,
            hidden_size=None,
            approx = None,
        s = None,
        lev = None,
        filter_kind = "haar",
        k = 10,
        keep_low_freq = None,
        node_mode = "time",
        dropout = 0.0,
        graph_temperature = 0.2,
        add_self_loops = False,
    ):
        super().__init__()

        # Backward compatibility for the old call style:
        # FreqGraphEncoder(signal_length, num_nodes, hidden_channels, args, ...)
        if hidden_size is not None and not isinstance(hidden_size, int):
            hidden_size = num_ts
        num_ts = pred_length
        pred_length = None

        if hidden_size is None:
            raise ValueError("hidden_size must be provided")

        if node_mode not in {"frequency", "sensor", "time"}:
            raise ValueError(
                "node_mode must be one of {'frequency', 'sensor', 'time'}"
            )

        self.pred_length = pred_length
        self.signal_len = signal_length
        self.num_ts = num_ts
        self.hidden_size = hidden_size
        self.approx = approx
        self.s = s
        self.lev = lev
        self.filter_kind = filter_kind

        self.k = int(k)
        self.keep_low_freq = keep_low_freq
        self.node_mode = node_mode
        self.graph_temperature = float(graph_temperature)
        self.add_self_loops = add_self_loops

        # Lazy layers infer the input channel count at the first forward pass.
        self.spectral_proj = nn.LazyLinear(hidden_size)
        self.spectral_norm = nn.LayerNorm(hidden_size)
        self.freq_gate = nn.LazyLinear(1)

        self.time_proj = nn.LazyLinear(hidden_size)
        self.time_norm = nn.LayerNorm(hidden_size)

        self.dropout = nn.Dropout(dropout)
        self.num_freq_bins = None
        self.num_nodes = None


        def _fft_length(self, time_length):
            if self.signal_len is None:
                return time_length
            return max(int(self.signal_len), 1)


        def _select_frequency_bins(self, spectrum):
            if self.keep_low_freq is None:
                return spectrum
            keep = min(int(self.keep_low_freq), spectrum.size(1))
            return spectrum[:, :keep]


        def _spectral_embedding(self, spectrum):
            # [B, F, N, D] complex -> [B, F, N, 2D] real-valued features.
            spec_feat = torch.cat([spectrum.real, spectrum.imag], dim=-1)
            spec_feat = torch.log1p(spec_feat.abs()) * spec_feat.sign()
            spec_feat = self.spectral_proj(spec_feat)
            spec_feat = self.spectral_norm(spec_feat)
            return self.dropout(fun.gelu(spec_feat))


        def _align_time_length(self, x, target_length):
            if x.size(1) == target_length:
                return x
            if x.size(1) > target_length:
                return x[:, :target_length]

            pad_len = target_length - x.size(1)
            return fun.pad(x, pad=(0, 0, 0, 0, 0, pad_len))


        def flatten_nodes(self, feat_bfnd):
            """
            feat_bfnd: [B, F, N, D]
            return: [B, N*F, D]
            """
            batch_size, freq_bins, num_ts, hidden_size = feat_bfnd.shape
            x_nodes = feat_bfnd.permute(0, 2, 1, 3).contiguous()
            return x_nodes.view(batch_size, num_ts * freq_bins, hidden_size)


        def knn_graph_cosine(self, x_nodes, k=None):
            """
            x_nodes: [B, M, D]
            returns edge_index [2, E] and edge_weight [E] with batch offsets.
            """
            batch_size, num_nodes, _ = x_nodes.shape
            device = x_nodes.device
            dtype = x_nodes.dtype
            k = self.k if k is None else int(k)
            k = min(k, num_nodes - 1)
            if k <= 0:
                return (
                    torch.empty(2, 0, dtype=torch.long, device=device),
                    torch.empty(0, dtype=dtype, device=device),
                )

            x_norm = fun.normalize(x_nodes, dim=-1, eps=1e-12)
            sim = torch.matmul(x_norm, x_norm.transpose(-1, -2))

            diag = torch.eye(num_nodes, device=device, dtype=torch.bool).unsqueeze(0)
            sim = sim.masked_fill(diag, float("-inf"))

            values, indices = torch.topk(sim, k=k, dim=-1)
            edge_weight = fun.softmax(values / self.graph_temperature, dim=-1)

            src = torch.arange(num_nodes, device=device)[None, :, None]
            src = src.expand(batch_size, num_nodes, k)

            offsets = (torch.arange(batch_size, device=device) * num_nodes)
            offsets = offsets[:, None, None]

            src = (src + offsets).reshape(-1)
            dst = (indices + offsets).reshape(-1)
            edge_weight = edge_weight.reshape(-1).to(dtype)

            edge_index = torch.stack([src, dst], dim=0).long()

            if self.add_self_loops:
                loop_nodes = torch.arange(
                    batch_size * num_nodes,
                    device=device,
                    dtype=torch.long,
                )
                loop_index = torch.stack([loop_nodes, loop_nodes], dim=0)
                loop_weight = torch.ones(
                    batch_size * num_nodes,
                    device=device,
                    dtype=edge_weight.dtype,
                )
                edge_index = torch.cat([edge_index, loop_index], dim=1)
                edge_weight = torch.cat([edge_weight, loop_weight], dim=0)

            return edge_index, edge_weight

    def forward(self, x):
        """
        x: [B, T, N, D]
        returns:
          freq_nodes: [B, M, H]
          edge_index: [2, E]
          edge_weight: [E]
        """
        if x.dim() != 4:
            raise ValueError(f"Expected x shaped [B,T,N,D], got {tuple(x.shape)}")

        batch_size, time_length, num_ts, _ = x.shape
        fft_len = self._fft_length(time_length)

        spectrum = torch.fft.rfft(x, n=fft_len, dim=1, norm="ortho")
        spectrum = self._select_frequency_bins(spectrum)

        freq_emb = self._spectral_embedding(spectrum)
        self.num_freq_bins = freq_emb.size(1)

        if self.node_mode == "frequency":
            freq_nodes = self.flatten_nodes(freq_emb)
        elif self.node_mode == "sensor":
            gate = self.freq_gate(freq_emb).squeeze(-1)
            gate = fun.softmax(gate, dim=1).unsqueeze(-1)
            freq_nodes = torch.sum(freq_emb * gate, dim=1)
        else:
            gate = torch.sigmoid(self.freq_gate(freq_emb))
            gated_spectrum = spectrum * gate.to(spectrum.dtype)
            time_view = torch.fft.irfft(
                gated_spectrum,
                n=fft_len,
                dim=1,
                norm="ortho",
            )
            time_view = self._align_time_length(time_view, time_length)
            time_view = self.time_proj(time_view)
            time_view = self.time_norm(time_view)
            time_view = self.dropout(fun.gelu(time_view))
            freq_nodes = time_view.contiguous().view(
                batch_size,
                time_length * num_ts,
                self.hidden_size,
            )

        self.num_nodes = freq_nodes.size(1)
        edge_index, edge_weight = self.knn_graph_cosine(freq_nodes, self.k)
        return freq_nodes, edge_index, edge_weight


    def create_filter(num_nodes):
        filt = nn.Parameter(torch.Tensor(num_nodes, 1))
        nn.init.normal_(filt, mean=1, std=0.1)
        return filt


    def pad_to_pow2(x, dim=1):
        """
        Pad one dimension to the next power of two.
        Returns the padded tensor and the original length.
        """
        length = x.shape[dim]
        padded_length = 1 << (length - 1).bit_length()
        if padded_length == length:
            return x, length

        pad_len = padded_length - length
        pad = [0, 0] * x.dim()
        right_pad_index = 2 * (x.dim() - dim - 1) + 1
        pad[right_pad_index] = pad_len
        return fun.pad(x, pad=tuple(pad)), length