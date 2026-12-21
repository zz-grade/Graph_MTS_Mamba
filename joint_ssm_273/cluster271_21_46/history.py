"""271-46 receiver history, with one delayed sum and contrast per mode."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

K = 8
RANK = 3
WIDTH = 32


class Record(NamedTuple):
    code: torch.Tensor  # [batch, time, group-member, 8]
    content: torch.Tensor  # [batch, time, group-member, 3]


def previous_state(record, keep, chunk=32):
    """Parallel affine prefix within each chunk. Index t contains states up to t-1.

    Empty observations age the state, as in 43. Codes and content of masked-out
    positions cannot be written. Every keep is in [0.5, 1]. Accumulate in at
    least fp32: no division by a product smaller than 2**-32.
    """
    code, content = record
    if code.shape != keep.shape or content.shape[:-1] != code.shape[:-1]:
        raise ValueError("inconsistent code, content and retention shapes")
    if not 1 <= chunk <= 32:
        raise ValueError("chunk must be in [1, 32]")
    dtype = torch.float64 if code.dtype == torch.float64 else torch.float32
    code, content, keep = (x.to(dtype) for x in (code, content, keep))
    inputs = torch.cat((code.unsqueeze(-1), code.unsqueeze(-1) * content.unsqueeze(-2)), -1)
    carry = torch.zeros_like(inputs[:, :1])
    states = [carry]
    for start in range(0, inputs.size(1) - 1, chunk):
        stop = min(start + chunk, inputs.size(1) - 1)
        scale = keep[:, start:stop].log().cumsum(1).exp().unsqueeze(-1)
        block = scale * (carry + (inputs[:, start:stop] / scale).cumsum(1))
        states.append(block)
        carry = block[:, -1:]
    return torch.cat(states, 1)


def retrieve(query, state, keys, values, basis, valid):
    """Same keys, normalized weights, and null read as 43, with stored values v_j+B_j p_s.

    Factor the contribution of records before the readout. No division by
    individual masses and no [batch,time,receiver,8,32] tensor are needed.
    """
    mass = state[..., 0]
    score = F.linear(query[..., :-1], keys) / math.sqrt(keys.size(-1))
    null = query[..., -1:]
    # Missing modes have exactly zero statistics. Avoid letting their unused
    # logits underflow the null term, especially when the history is empty.
    live = torch.where(mass > 0, score, null)
    shift = torch.maximum(live.amax(-1, keepdim=True), null).detach()
    # Positive shifted logits are possible only for unoccupied modes.
    affinity = (score - shift).clamp_max(20.0).exp()
    weight = mass * affinity
    empty = (null - shift).exp()
    total = (weight.sum(-1, keepdim=True) + empty).clamp_min(torch.finfo(weight.dtype).tiny)
    base = (weight / total) @ values
    detail = ((affinity.unsqueeze(-1) * state[..., 1:]) / total.unsqueeze(-1)).flatten(-2)
    response = base + detail @ basis.flatten(0, 1)
    return response * valid[:, :, None, None], empty / total


def choose(logits, cutoff, valid):
    """Strict comparison to the null logit, with a soft straight-through backward."""
    a, j = torch.max(logits[..., 1:], dim=-1)
    entered = (a - logits[..., 0] > cutoff) & valid[..., None].bool()
    hard = torch.zeros_like(logits[..., 1:]).scatter_(
        -1, j[..., None], entered[..., None].to(logits.dtype)
    )
    if torch.is_grad_enabled() and logits.requires_grad:
        relaxed = F.softmax(torch.cat((logits[..., :1], logits[..., 1:] - cutoff), -1), -1)
        # Subtract the identical detached term first for exact one-hot/zero values.
        hard = hard + (relaxed[..., 1:] - relaxed[..., 1:].detach()) * valid[:, :, None, None]
    return hard


class Traces(NamedTuple):
    total: torch.Tensor
    contrast: torch.Tensor


def _total_before(record, base, delta, contrast, chunk):
    """S[t] = base[t] S[t-1] + delta[t] D[t-1] + write[t], return S[t-1].

    D has already been scanned and is delayed one step. No division by a
    product smaller than 0.5**32. Keep the prefix in at least float32.
    """
    dtype = contrast.dtype
    code, content = record.code.to(dtype), record.content.to(dtype)
    previous = torch.zeros_like(contrast[:, :1])
    states = [previous]
    for i in range(0, code.size(1) - 1, chunk):
        step = slice(i, min(i + chunk, code.size(1) - 1))
        pulse = code[:, step].unsqueeze(-1)
        own = torch.cat((pulse, pulse * content[:, step].unsqueeze(-2)), -1)
        increment = torch.addcmul(own, delta[:, step].to(dtype).unsqueeze(-1), contrast[:, step])
        power = base[:, step].to(dtype).log().cumsum(1).exp().unsqueeze(-1)
        block = power * (previous + (increment / power).cumsum(1))
        states.append(block)
        previous = block[:, -1:]
    return torch.cat(states, dim=1)


class ContentMemory(nn.Module):
    """Free writes with the same initialization and parameter names as 271-46."""

    def __init__(self, span, seed=2021):
        super().__init__()
        self.cutoff = 0.0
        with torch.random.fork_rng(devices=[]):
            # Keep the RNG offsets of the original 42A query initializer.
            torch.random.default_generator.manual_seed(2714200 + seed)
            nn.Linear(64, 64, bias=False)
            nn.Linear(64, 2)
            relation = nn.Linear(64, 33, bias=False)
            main = nn.Linear(128, 33, bias=False)
            output = nn.Linear(128, 128, bias=False)
            nn.init.zeros_(output.weight)

            torch.random.default_generator.manual_seed(2714300 + seed)
            self.encoder = nn.Linear(64, K + 1)
            key, value = torch.empty(K, WIDTH), torch.empty(K, WIDTH)
            nn.init.normal_(key, std=0.5)
            nn.init.normal_(value, std=0.5)
            start = math.exp(-math.log(2.0) / math.sqrt(span))
            self.decay = nn.Parameter(torch.full((K,), math.log((start - 0.5) / (1.0 - start))))
            self.key, self.value = nn.Parameter(key), nn.Parameter(value)
            self.relation_query, self.main_query, self.output = relation, main, output

            torch.random.default_generator.manual_seed(2714400 + seed)
            self.coupling = nn.Parameter(torch.zeros(K, K))
            self.content = nn.Linear(64, RANK, bias=False)
            nn.init.zeros_(self.content.weight)
            self.basis = nn.Parameter(torch.empty(K, RANK, WIDTH))
            for block in self.basis.unbind(0):
                nn.init.orthogonal_(block)

            torch.random.default_generator.manual_seed(2714600 + seed)
            self.axis = nn.Parameter(F.normalize(torch.randn(K, RANK), dim=-1))
            self.persistence = nn.Parameter(torch.zeros(K))

    def retention(self):
        return 0.5 + 0.5 * self.decay.sigmoid()

    def query(self, z1, z2, u):
        a = self.relation_query(F.layer_norm(torch.cat((z1, z2), -1), (64,)))
        b = self.main_query(F.layer_norm(u, (128,)))
        return a / math.sqrt(2.0) + b.unsqueeze(2) / math.sqrt(2.0)

    def store(self, z1, incoming, valid):
        raw = torch.cat((z1, incoming), -1)
        obs = F.layer_norm(raw, (raw.size(-1),))
        code = choose(self.encoder(obs), self.cutoff, valid)
        # A nonzero latent in a null record makes no forward contribution.
        return Record(code, self.content(obs).tanh())

    def factors(self, code, *, fixed=False):
        if fixed:
            return self.retention().expand_as(code)
        return 0.5 + 0.5 * torch.sigmoid(self.decay + F.linear(code, self.coupling))

    def directions(self):
        return F.normalize(self.axis, dim=-1, eps=1.0e-6)

    def placement(self, record):
        """Signed share. the two nonnegative write fractions are (1 +/- r)/2."""
        return F.linear(record.content, self.directions()).tanh()

    def preference(self, query, valid):
        """Project the query on the very same content axis in the value space."""
        if (
            query.ndim != 4
            or query.size(-1) != WIDTH + 1
            or valid.shape != query.shape[:2]
            or query.size(1) == 0
        ):
            raise ValueError("expected a nonempty sequence of queries and a matching mask")
        # basis[j] has shape [3,32]. Move the unit axis into its 32-D space.
        dirs = (self.basis * self.directions().unsqueeze(-1)).sum(1)
        x = F.linear(query[..., :-1], dirs).tanh()
        return x * valid[:, :, None, None].to(x.dtype)

    def rates(self, code, query, preference, *, use_keep=True):
        """A bounded zero-mean change about the 44 retention for each mode."""
        base = self.factors(code)
        if not use_keep:
            return base, torch.zeros_like(base)
        score = F.linear(query[..., :-1], self.key) / math.sqrt(WIDTH)
        versus_null = torch.sigmoid(score - query[..., -1:])
        # This is the slope of 44's retention w.r.t. its logit. It is <= both
        # distances to 0.5 and 1, including when base is numerically saturated.
        slope = (1.0 - base) * (2.0 * base - 1.0)
        delta = slope * self.persistence.tanh() * versus_null * preference
        return base, delta

    def states(self, record, query, valid, *, use_keep=True, preference=None, chunk=32):
        """Two [B,T,R,8,4] traces. Query t affects states only after t."""
        if (
            record.code.ndim != 4
            or record.code.size(-1) != K
            or record.content.shape != (*record.code.shape[:-1], RANK)
            or query.shape != (*record.code.shape[:-1], WIDTH + 1)
            or valid.shape != record.code.shape[:2]
            or not query.size(1)
        ):
            raise ValueError("inconsistent event, query or validity axes")
        if preference is None:
            preference = self.preference(query, valid)
        if preference.shape != record.code.shape:
            raise ValueError("one preference per mode is required")
        base, delta = self.rates(record.code, query, preference, use_keep=use_keep)
        # Keep query effects out of the contrast source. In particular a
        # neutral write can never acquire a preference through repeated reads.
        signed = Record(record.code * self.placement(record), record.content)
        contrast = previous_state(signed, base - delta.abs(), chunk=chunk)
        if use_keep:
            total = _total_before(record, base, delta, contrast, chunk)
        else:
            total = previous_state(record, base, chunk=chunk)
        return Traces(total, contrast)

    def response(self, query, state, valid, *, use_read=True, preference=None):
        """The factors act on counts and content together BEFORE normalizing."""
        total, contrast = state
        if total.shape != (*query.shape[:-1], K, 1 + RANK) or contrast.shape != total.shape:
            raise ValueError("expected two traces per mode")
        if use_read:
            if preference is None:
                preference = self.preference(query, valid)
            merged = torch.addcmul(total, preference.unsqueeze(-1), contrast)
        else:
            merged = total
        return retrieve(query, merged, self.key, self.value.tanh(), self.basis, valid)

    def read(
        self, query, events, valid, *, use_read=True, use_keep=True, history_query=None, chunk=32
    ):
        """Normally a single query feeds both paths. Only replays swap the past."""
        if (
            query.shape != (*events.code.shape[:-1], WIDTH + 1)
            or not query.size(1)
            or query.shape[:2] != valid.shape
        ):
            raise ValueError("query, record and mask mismatch")
        if not (use_read or use_keep):
            # Preserve 44 bit-for-bit for the explicit both-off control.
            old_state = previous_state(events, self.factors(events.code), chunk=chunk)
            return retrieve(query, old_state, self.key, self.value.tanh(), self.basis, valid)
        x = self.preference(query, valid)
        past = query if history_query is None else history_query
        memory = self.states(
            events,
            past,
            valid,
            use_keep=use_keep,
            preference=x if past is query else None,
            chunk=chunk,
        )
        return self.response(query, memory, valid, use_read=use_read, preference=x)
