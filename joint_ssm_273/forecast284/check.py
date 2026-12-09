import torch
from torch.nn import functional as F
from .retention import smooth_steps


def relative_error(actual, expected):
    # The fused scan contracts B and C on tensor cores. Around cancellation,
    # absolute per-element differences need to be measured against tensor scale.
    delta = actual - expected
    rms = (delta.norm() / expected.norm().clamp_min(1e-12)).item()
    peak = (delta.abs().max() / expected.abs().max().clamp_min(1e-12)).item()
    return max(rms, peak)


def verify_scan(model):
    gen = torch.Generator(device="cuda").manual_seed(712)
    def sampled(*shape):
        return torch.randn(*shape, device="cuda", generator=gen, requires_grad=True)
    x, dt = sampled(2, 9, 3, 32), sampled(2, 9, 3)
    b, c = sampled(2, 9, 3, 64), sampled(2, 9, 3, 64)
    core = model.native.seq[0]
    raw = F.softplus(dt + core.dt_bias[5:])
    strength = core.A_log[5:].exp()
    y, final = model.scan(x, dt, b, c, slice(5,8), None, True)
    state = torch.zeros_like(final)
    rate = raw[:, 0]
    outputs = []
    for t in range(dt.size(1)):
        if model.mode == "reset":
            factor = torch.zeros_like(rate)
        elif model.mode == "fixed":
            factor = (-model.initial_step * strength).exp()
        else:
            alpha = model.response_logit.sigmoid()
            rate = rate if t == 0 else rate + alpha * (raw[:, t] - rate)
            factor = (-rate * strength).exp()
        write = (raw[:, t, :, None] * x[:, t]).unsqueeze(-1) * b[:, t].unsqueeze(-2)
        state = factor[..., None, None] * state + write
        outputs.append((state * c[:, t].unsqueeze(-2)).sum(-1))
    target = torch.stack(outputs,1)
    errors = [relative_error(y,target), relative_error(final,state)]
    probe = torch.randn(y.shape, device=y.device, generator=gen)
    probe_state = torch.randn(final.shape, device=y.device, generator=gen)
    params = [x, dt, b, c]
    if model.mode == "smooth":
        params.append(model.response_logit)
        torch.testing.assert_close(smooth_steps(raw, torch.ones(3,device="cuda")), raw)
    actual = torch.autograd.grad((y*probe).sum()+(final*probe_state).sum(), params)
    expected = torch.autograd.grad((target*probe).sum()+(state*probe_state).sum(), params)
    errors.extend(relative_error(a,e) for a,e in zip(actual,expected))
    assert max(errors) < (1e-5 if model.mode == "reset" else 4e-3), (model.mode,errors)
    # Same one-step impulse has identical initial write, next steps measure only carry.
    with torch.no_grad():
        impulse = torch.zeros_like(x)
        impulse[:,0] = 1
        read = model.scan(impulse, dt, torch.ones_like(b), torch.ones_like(c), slice(5,8), None)
        pulse_error = relative_error(read[:,0], (64*raw[:,0,:,None]).expand_as(read[:,0]))
        assert pulse_error < (1e-5 if model.mode == "reset" else 4e-3), (model.mode,pulse_error)
        tail = read[:,1].abs().max().item()
        assert (tail == 0) == (model.mode == "reset")
    return dict(max_relative_error=max(errors),output_max=(y-target).abs().max().item(), state_max=(final-state).abs().max().item(),
                gradient_max=max((a-e).abs().max().item() for a,e in zip(actual,expected)),
                impulse_relative_error=pulse_error, impulse_next=tail)
