"""Replace B's eight-channel historical read with one gain per group and time."""
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from .evidence import trace


class WriteParameters(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(32, 8, bias=False)
        self.evidence = nn.Linear(32, 8, bias=False)
        self.revision = nn.Linear(8, 32, bias=False)
        nn.init.zeros_(self.revision.weight)


class HistoricalRead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.main = nn.Linear(width, 8, bias=False)
        self.gate = nn.Linear(8, 1)
        nn.init.zeros_(self.main.weight)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)


def install(net):
    graph = net.graph
    if graph.mode != 'no_feedback' or graph.width != 32 or hasattr(graph, 'inner_write'):
        raise ValueError('Expected a fresh 32-channel no-feedback 271 group memory')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2021)
        graph.inner_write = WriteParameters().to(graph.fields.weight)
        graph.delayed_read = HistoricalRead(net.member_width).to(graph.fields.weight)
    net.forward = MethodType(forward, net)
    return net


def interaction(history, keep, current, evidence, demand, query_weight):
    draft = keep * history + current
    response = F.linear(F.rms_norm(draft, (32,), eps=1e-5), query_weight).tanh()
    return (evidence + response + evidence * response + demand).tanh()


def gain(joint, weight, bias):
    return 2 * F.linear(joint, weight, bias).sigmoid()


def outputs(net, x, valid, credit=False):
    graph = net.graph
    cell, reader = graph.inner_write, graph.delayed_read
    gate = reader.gate
    raw, current, keep, main_query, evidence, demand = trace(net, x, valid)
    with torch.no_grad():
        previous = F.pad(raw[:, :-1], (0, 0, 0, 0, 1, 0))
        joint = interaction(previous, keep, current, evidence, demand, cell.query.weight)
        factor = gain(joint, gate.weight, gate.bias)
        # H+(g-1)K equals W+gK and recovers H exactly at unit gain.
        signal = F.layer_norm(raw + (factor - 1) * keep * previous, (32,)) * valid[:, :, None, None]
    if not credit:
        return signal, raw, factor
    if x.size(1) < 2:
        raise ValueError('The routed forecast requires at least two observed steps')

    old = raw[:, -2]
    k, u = keep[:, -1].detach(), current[:, -1].detach()
    e = cell.evidence(F.rms_norm(u, (32,), eps=1e-5))
    q = reader.main(main_query[:, -1].detach())
    # Keep the instantaneous write constant. H=K+W is still differentiated
    # through the earlier memory in K when crediting the writer. Credit only
    # the difference from the unit-gain read, like B's extra-read-only rule.
    base = raw[:, -1].detach()
    mask = valid[:, -1, None, None]

    def endpoint(h, writer):
        weights = cell.query.weight, gate.weight, gate.bias
        ev, query = e, q
        if writer:
            weights = tuple(w.detach() for w in weights)
            ev, query = ev.detach(), query.detach()
        j = interaction(h, k, u, ev, query, weights[0])
        g = gain(j, *weights[1:])
        carry = k * h
        h_fixed_write = base + (carry - carry.detach())
        adjusted = F.layer_norm(h_fixed_write + (g - 1) * carry, (32,))
        return (adjusted - F.layer_norm(h_fixed_write, (32,))) * mask

    return signal, endpoint(old.detach(), False), endpoint(old, True), current


def forward(net, x, valid, *args):
    if net.training and torch.is_grad_enabled():
        signal, reader, writer, _ = outputs(net, x, valid, credit=True)
        surrogate = (reader - reader.detach()) + (writer - writer.detach())
        signal = torch.cat((signal[:, :-1], signal[:, -1:] + surrogate[:, None]), dim=1)
    else:
        signal, _, _ = outputs(net, x, valid)
    return net.main_logits(x, valid, signal)


