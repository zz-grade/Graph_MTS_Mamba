"""A3 graph reads and four write-back alternatives. No classifier or CUDA imports."""
import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("a_r2", "w1_sum", "w2_scale", "w3_gate", "w4_split")


def features(graph, x, valid, conv):
    """Use the original raw branch for fields and its one-step second-layer graph."""
    assert graph.arm == "raw"
    fields = graph.fields1(x, valid, conv)
    v = fields[0].tanh().index_select(2, graph.which_member)
    r1 = graph.layer(fields, valid)
    z1 = graph.project1(v * r1.index_select(2, graph.which_group))
    r2 = graph.layer(graph.fields2(z1).chunk(4, -1), valid, second=True)
    # P2 is shared and linear. Keep the original A3 member layout for A3, W1-W3.
    return z1, r2


def install(net, arm, groups):
    """All new trainable parameters belong to the existing frozen read-out optimizer."""
    if arm not in ARMS:
        raise ValueError(arm)
    net.arm = arm
    read = net.read_pair
    weight = read.weight
    d = net.member_width
    assert weight.shape == (d, 2*d) and not weight[:, d:].count_nonzero()
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(2714000 + 2021)
        if arm in ("w2_scale", "w4_split"):
            read.alpha = nn.Parameter(weight.new_ones(d))
        if arm == "w3_gate":
            read.gate = nn.Linear(d, d).to(weight)
            read.gate.bias.zero_()
        if arm == "w4_split":
            # W1 blocks come from the exact same A3 initialization.
            for name, port in list(net.outputs.items()):
                n = len(net.memberships[int(name)])
                compact = nn.Linear(n * 32, d, bias=False).to(weight)
                compact.weight.copy_(port.weight.view(d, n, 64)[:, :, :32].reshape(d, -1))
                net.outputs[name] = compact
            # A block per group, applied to one z2 per group, regardless of group size.
            read.groups = nn.Linear(len(groups) * 32, d, bias=False).to(weight)
            read.beta = nn.Parameter(weight.new_ones(d))
            weight.zero_()  # both halves are graph maps in W4


def owners(net, states, mapping):
    """Per-variable projection followed by the shared graph map, then sum."""
    b, t = states.shape[:2]
    total = states.new_zeros(b, t, net.member_width)
    if hasattr(net, "fanins"):
        for ids, _, slots in net.fanins:
            own = states.index_select(2, slots).reshape(b*t, len(ids), -1).transpose(0, 1)
            ports = torch.stack([net.outputs[str(i)].weight for i in ids])
            q = F.linear(torch.bmm(own, ports.transpose(1, 2)), mapping)
            total = total + q.sum(0).reshape(b, t, -1)
    else:
        for key, port in net.outputs.items():
            own = states[:, :, net.memberships[int(key)], :].flatten(2)
            total = total + F.linear(port(own), mapping)
    return total


def residual(net, z1, r2):
    """Return the residual only. A3 itself delegates to the original 271 delta."""
    read, graph = net.read_pair, net.graph
    left, right = read.weight.chunk(2, 1)
    if net.arm == "w4_split":
        q1 = owners(net, z1, left)
        q2 = F.linear(read.groups(graph.project2(r2).flatten(2)), right)
        return read.alpha * q1 + read.beta * q2
    z2 = graph.project2(r2.index_select(2, graph.which_group))
    q = owners(net, torch.cat((z1, z2), -1), right)
    if net.arm == "w1_sum":
        return q
    if net.arm == "w2_scale":
        return read.alpha * q
    if net.arm == "w3_gate":
        return read.gate(q).sigmoid() * q
    raise ValueError(net.arm)
