"""271-77B reference implementation. All non-self ordered pairs are retained."""
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

if "." in __package__:
    from ..s271_76_base.block import Base271, R, prefix
else:
    from s271_76_base.block import Base271, R, prefix


def linear(i, o):
    return nn.Linear(i, o, bias=False)


class Change(nn.Module):
    def __init__(self):
        super().__init__()
        self.time = linear(64, 16)
        self.node = linear(32, 32)
        self.g = linear(32, 16)
        self.m = linear(80, 16)
        self.out = linear(16, 32)

    def forward(self, e, eligible, source, target, reverse, n, mode):
        # All ordered non-self pairs. Source-major for the outgoing messages.
        if mode == "mismatch":
            prior = e[:, :-1].roll(1, 0)
            changes = torch.cat([prior[:, 1:] - prior[:, :-1], e[:, 2:] - prior[:, 1:]], -1)
        else:
            de = e.diff(dim=1)
            changes = torch.cat([de[:, :-1], de[:, 1:]], -1)
        d = F.silu(self.time(changes)) * eligible[:, :, None, None]
        out = d.unflatten(2, (n, n-1)).mean(3)
        inc = d.index_select(2, reverse).unflatten(2, (n, n-1)).mean(3)
        member = F.silu(self.node(torch.cat([out, inc], -1)))
        context = torch.cat([d, member.index_select(2, source), member.index_select(2, target)], -1)
        product = self.g(e[:, 2:]) * self.m(context)
        return F.pad(self.out(product.mean(2)), (0, 0, 2, 0))


class Graph77(nn.Module):
    def __init__(self, graph):
        super().__init__()
        self.node_weight = graph.node_weight
        self.fields = graph.fields
        self.register_buffer("ids", graph.ids)
        self.register_buffer("incidence", graph.incidence)
        self.change = Change()
        self.sizes = []
        for i, row in enumerate(self.incidence.cpu()):
            ids = row.nonzero().flatten()
            n = len(ids)
            src, dst = torch.where(~torch.eye(n, dtype=torch.bool))
            self.sizes.append(n)
            indices = torch.stack([ids[src], ids[dst], src, dst, (dst*n+src).argsort()])
            self.register_buffer(f"indices{i}", indices, persistent=False)
        self.mode = "real"
        self.capture = False
        self.record = None
        self.correction = None

    def forward(self, x, valid, conv):
        batch, t = x.shape[:2]
        mask = valid[:, :, None, None]
        raw = (x * valid.unsqueeze(-1)).index_select(-1, self.ids).transpose(1, 2)
        weights = torch.einsum("cd,dvk->vck", self.node_weight, conv.weight.index_select(1, self.ids))
        value = F.conv1d(F.pad(raw, (weights.size(-1)-1, 0), mode="replicate"),
                         weights.flatten(0, 1).unsqueeze(1), groups=raw.size(1))
        value = value.unflatten(1, (-1, 16)).permute(0, 3, 1, 2)
        v, k, a, _, b = self.fields(F.layer_norm(value, (16,))).chunk(5, -1)
        m = self.incidence
        b = torch.einsum("btvc,gv->btgc", b, m / m.sum(1, keepdim=True)).sigmoid()
        def pack(z):
            return z.permute(0, 3, 1, 2).reshape(batch * R, t, -1).contiguous()
        def unpack(z):
            return z.reshape(batch, R, t, -1).permute(0, 2, 3, 1)
        v, k = pack(v.tanh()), pack(k.tanh())
        a, b = pack(1-mask*(1-a.sigmoid())), pack(1-mask*(1-b))
        past = F.pad(prefix(a, (1-a)*v)[:, :-1], (0, 0, 1, 0))
        size = m.sum(1)
        joint = (F.linear(past, m)*F.linear(k, m) - F.linear(past*k, m))/(size*(size-1))
        if self.mode not in ("real", "off", "mismatch"):
            raise ValueError(self.mode)
        if self.mode == "mismatch" and (self.training or batch < 2):
            raise ValueError("Mismatch requires two or more samples at evaluation")
        if self.mode == "off" or t < 4:
            correction = torch.zeros_like(unpack(joint))
        else:
            # Edge E_t requires an earlier sender state. Exclude the padded start.
            evidence = valid.bool() & F.pad(valid[:, :-1].bool(), (1, 0), value=False)
            eligible = evidence.unfold(1, 3, 1).all(-1)
            q, key = unpack(past).contiguous(), unpack(k).contiguous()
            changes = []
            for i, n in enumerate(self.sizes):
                s, t_idx, src, dst, rev = getattr(self, f"indices{i}").unbind(0)
                edge = q.index_select(2, s) * key.index_select(2, t_idx)
                changes.append(self.change(edge, eligible, src, dst, rev, n, self.mode))
            correction = torch.stack(changes, dim=2)
        self.correction = correction
        if self.capture:
            self.record = (unpack(joint).detach(), correction.detach(), unpack(past).detach(),
                           unpack(k).detach(), unpack(b).detach())
        combined = joint + pack(correction)
        return F.layer_norm(unpack(prefix(b, (1-b)*combined)), (R,)) * mask


@torch.no_grad()
def _init_ports(net, seed):
    """Recreate the UEA graph draws independently of the provided backbone."""
    named = net.task != "reconstruction"
    stream = torch.Generator().manual_seed(seed)
    fields = [("node", net.graph.node_weight)]
    fields.extend((k, p.weight) for k, p in net.outputs.items())
    fields.extend([("time", net.read_pair.weight), ("fields", net.graph.fields.weight)])
    for name, w in fields:
        if named:
            key = hashlib.sha256(json.dumps(name).encode()).hexdigest()
            stream = torch.Generator().manual_seed(seed + int(key[:8], 16))
        bound = torch.tensor(w.shape[1] ** -0.5, dtype=torch.float32)
        if named and name == "time":
            w = w[:, :128]
        w.copy_(torch.rand(w.shape, generator=stream) * (2 * bound) - bound)
    net.read_pair.weight[:, 128:].zero_()


class S27177B(Base271):
    """Use one core for the formal and direct routes. Construct before the optimizer.

    core: same input embedding, seq and heads as s271_76_base. For forecasting
    supply core.out (channel mapping) and core.time (history -> horizon).
    frozen=True is the separate frozen-classifier protocol. It changes
    requires_grad and training modes on the actual shared core modules.
    """
    def __init__(self, core, members, *, task="classification", frozen=False,
                 seed=2021):
        if frozen and task != "classification":
            raise ValueError("The reported frozen trial was classification only")
        # Construct on CPU before moving the wrapper to the training device.
        with torch.random.fork_rng(devices=[]):
            super().__init__(core, members, task="reconstruction" if task == "forecast" else task)
            self.task = task
            if task == "forecast":
                self.native.time = core.time
            _init_ports(self, seed)
            torch.random.default_generator.manual_seed(seed)
            self.graph = Graph77(self.graph)
        self.frozen = frozen
        if frozen:
            self.embedding.requires_grad_(False).eval()
            self.native.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        if self.frozen:
            self.embedding.eval()
            self.native.eval()
        return self

    def _project(self, z):
        if self.task == "forecast":
            return self.native.time(z.transpose(1, 2)).transpose(1, 2)
        return z

    def forward(self, x, valid=None):
        return self._project(super().forward(x, valid))

    def direct(self, x, valid=None):
        return self._project(super().direct(x, valid))

    def objective(self, x, target, valid=None, *, future_mask=None):
        """Return total, formal and direct loss. Frozen direct loss is omitted.

        target is a class index, a boolean reconstruction mask, or the actual
        future tensor, respectively. future_mask serves only the forecast loss.
        """
        if self.task == "forecast":
            formal, direct = self.paired(x, valid)
            if target.shape != formal.shape:
                raise ValueError("Expected future values [batch, horizon, variable]")
            if future_mask is None:
                future_mask = torch.ones_like(target, dtype=torch.bool)
            if (future_mask.dtype != torch.bool or future_mask.shape != target.shape
                    or not future_mask.any()):
                raise ValueError("Expected a nonempty boolean future mask matching target")
            def loss(z):
                return F.mse_loss(z[future_mask], target[future_mask])
            a, b = loss(formal), loss(direct)
            return (4*a + 4*b) / 9., a, b
        if future_mask is not None:
            raise ValueError("future_mask applies only to forecasting")
        if self.frozen:
            ce = F.cross_entropy(self(x, valid), target)
            return ce, ce, None
        return super().objective(x, target, valid)
