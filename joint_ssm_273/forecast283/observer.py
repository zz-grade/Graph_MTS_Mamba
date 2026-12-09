"""Seven channels, five unconstrained heads, three subgraph-restricted states."""
import torch
from torch import nn
from torch.nn import functional as F
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from model import Joint
from forecast282 import data
from forecast282.readout import HorizonRead


class GroupStateForecast(nn.Module):
    # Same causal member encoder and instantaneous evidence as 282. The subsequent
    # native relation head is the only state accumulating this group evidence.
    relations = HorizonRead.relations

    def __init__(self, groups):
        super().__init__()
        data.seed()
        self.native = data.Regressor(7, "forecast", "mamba2").cuda()
        init = Joint(self.native, groups, (16, 32, 128))
        self.node, self.fields = init.node, init.fields
        self.register_buffer("ids", init.ids)
        self.register_buffer("inc", init.inc)
        self.carry = False
        self.lift = nn.Linear(32, 128, bias=False)
        self.aux_direction = nn.Parameter(torch.randn(3, 2, 64) / 8)
        self.aux_target = nn.Parameter(torch.zeros(3, 7, 2, 32))
        mask = torch.zeros(3, 7)
        for g, members in enumerate(groups):
            mask[g, members] = 1.
        self.register_buffer("membership", mask)
        core = self.native.seq[0]
        assert (core.nheads, core.headdim, core.d_state, core.ngroups) == (8, 32, 64, 1)
        assert core.in_proj.bias is None and core.rmsnorm and len(groups) == 3
        assert set(self.ids.tolist()) == set(range(7))
        # Native projection layout: z[256], x[256], B[64], C[64], dt[8].
        project_rows, conv_rows = [], []
        for h in range(5, 8):
            z = list(range(h*32, (h+1)*32))
            project_rows.append(z + [i+256 for i in z] + list(range(512,640)) + [640+h])
            conv_rows.extend(z + list(range(256,384)))
        self.register_buffer("project_rows", torch.tensor(project_rows))
        self.register_buffer("conv_rows", torch.tensor(conv_rows))
        self.register_buffer("free_rows", torch.tensor(list(range(160)) + list(range(256,384))))

    def causal_conv(self, x, rows):
        conv = self.native.seq[0].conv1d
        out = F.conv1d(x.transpose(1, 2), conv.weight[rows], conv.bias[rows],
                       padding=conv.kernel_size[0]-1, groups=len(rows))
        return F.silu(out[:, :, :x.shape[1]].transpose(1, 2))

    def scan(self, x, dt, b, c, head_slice, skip, states=False):
        core = self.native.seq[0]
        return mamba_chunk_scan_combined(
            x.contiguous(), dt.contiguous(), -core.A_log[head_slice].float().exp(),
            b.contiguous(), c.contiguous(), chunk_size=core.chunk_size,
            D=skip, dt_bias=core.dt_bias[head_slice], dt_softplus=True,
            return_final_states=states)

    def free(self, x, dropout_mask):
        main = self.native
        emb = main.embedding
        tokens = (emb.value_embedding(x) + emb.position_embedding(x)) * dropout_mask
        core = main.seq[0]
        z, xbc, dt = core.in_proj(tokens).split((256, 384, 8), -1)
        local = self.causal_conv(xbc.index_select(2, self.free_rows), self.free_rows)
        drive, b, c = local.split((160,64,64), -1)
        y = self.scan(drive.unflatten(-1, (5,32)), dt[:,:,:5], b.unsqueeze(2), c.unsqueeze(2),
                      slice(0,5), core.D[:5])
        return y.flatten(2), z[:,:,:160]

    def local(self, x, states=True):
        core = self.native.seq[0]
        evidence = self.relations(x)
        weights = core.in_proj.weight[self.project_rows] @ self.lift.weight
        local = torch.einsum("btgr,gor->btgo", evidence, weights)
        z, xbc, dt = local.split((32,160,1), -1)
        local = self.causal_conv(xbc.flatten(2), self.conv_rows).unflatten(-1, (3,160))
        drive, b, c = local.split((32,64,64), -1)
        result = self.scan(drive, dt.squeeze(-1), b, c, slice(5,8), None, states)
        if states:
            y, final = result
        else:
            y, final = result, None
        return y.flatten(2), z.flatten(2), final

    def forward(self, x, donor, shuffled, dropout_mask, auxiliary=True):
        main = self.native
        free_y, free_z = self.free(x, dropout_mask)
        batch, time, channels = x.shape
        if shuffled:
            # One counterfactual per target: its complete trajectory is retained.
            own = torch.eye(channels, device=x.device, dtype=torch.bool)[:, None, None, :]
            views = torch.where(own, x[None], donor[None])
        else:
            views = x[None]
        repeats = views.shape[0]
        y, z, final = self.local(views.flatten(0, 1), auxiliary)
        y = torch.cat((free_y.repeat(repeats,1,1), y), -1)
        z = torch.cat((free_z.repeat(repeats,1,1), z), -1)
        core = main.seq[0]
        hidden = core.out_proj(core.norm(y, z))
        variables = main.out(main.seq[2](main.seq[1](hidden))).view(repeats, batch, time, channels)
        values = variables.diagonal(dim1=0, dim2=3) if shuffled else variables[0]
        forecast = main.time(values.transpose(1,2)).transpose(1,2)
        if not auxiliary:
            return forecast
        feature = torch.einsum("bgpn,ghn->bghp", final, self.aux_direction)
        pred = torch.einsum("bghp,gjhp->bgjh", feature, self.aux_target)
        pred = pred.reshape(repeats,batch,3,channels,2)
        aux = pred.diagonal(dim1=0, dim2=3).transpose(-1,-2) if shuffled else pred[0]
        return forecast, aux
