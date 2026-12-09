"""Restrict changes to the carry term of the three ETTh2 relation heads."""
import torch
from torch import nn
from torch.nn import functional as F
from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
from forecast283.observer import GroupStateForecast


def smooth_steps(raw, alpha):
    # Causal EMA with the first observation as its initial value.
    values = torch.cat((raw[:, :1], alpha * raw[:, 1:]), dim=1)
    offset = 1
    retention = 1 - alpha
    while offset < raw.shape[1]:
        values = torch.cat((values[:, :offset],
                            values[:, offset:] + retention * values[:, :-offset]), dim=1)
        retention = retention.square()
        offset *= 2
    return values


class RetentionForecast(GroupStateForecast):
    def __init__(self, groups, mode):
        super().__init__(groups)
        self.mode = mode
        core = self.native.seq[0]
        if mode == "fixed":
            # A_log already has a distinct trainable coordinate per group.
            self.register_buffer("initial_step", F.softplus(core.dt_bias[5:].detach()).clone())
        elif mode == "smooth":
            self.response_logit = nn.Parameter(torch.zeros(3))
        elif mode != "reset":
            raise ValueError(mode)

    def scan(self, x, dt, b, c, head_slice, skip, states=False):
        if head_slice.start == 0:
            return super().scan(x, dt, b, c, head_slice, skip, states)
        core = self.native.seq[0]
        write_step = F.softplus(dt + core.dt_bias[head_slice])
        if self.mode == "reset":
            # Each state's only term is the current outer product.
            y = x * (write_step * (b * c).sum(-1)).unsqueeze(-1)
            if not states:
                return y
            last = (write_step[:, -1, :, None] * x[:, -1]).unsqueeze(-1) * b[:, -1].unsqueeze(-2)
            return y, last
        if self.mode == "fixed":
            carry_step = self.initial_step.expand_as(write_step)
        else:
            carry_step = smooth_steps(write_step, self.response_logit.sigmoid())
        # Fused scan uses dt in both terms. Compensate B so dt * B is the original write.
        adjusted_b = b * (write_step / carry_step).unsqueeze(-1)
        return mamba_chunk_scan_combined(
            x.contiguous(), carry_step.contiguous(), -core.A_log[head_slice].float().exp(),
            adjusted_b.contiguous(), c.contiguous(), chunk_size=core.chunk_size,
            D=None, dt_softplus=False, return_final_states=states)
