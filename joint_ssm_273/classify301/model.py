"""Predictive groups initialize routing. The observed graph bounds eligibility."""
import math

import torch
from torch import nn

from classify291.bridge import ClassificationBridge
from classify298.model import RoutedMemory


class GraphPriorMemory(RoutedMemory):
    def __init__(self, native, groups, universe, evidence):
        selected = {tuple(e) for group in groups for e in group}
        allowed = set(map(tuple, universe))
        if not selected <= allowed or any(i >= j for i, j in allowed):
            raise ValueError("Expected canonical undirected edges within the observed graph")
        if groups != evidence["groups"] or sorted(selected) != list(map(tuple, evidence["pairs"])):
            raise ValueError("Predictive evidence does not match the fixed groups")
        ids = sorted({v for e in allowed for v in e})
        count = len(groups)
        ClassificationBridge.__init__(self, native, [ids for _ in groups], "real")
        self.slots0 = torch.arange(len(ids) * count)
        index = {v: k for k, v in enumerate(ids)}
        membership = torch.zeros(count, len(ids), len(ids))
        for g, edges in enumerate(groups):
            for i, j in edges:
                a, b = index[i], index[j]
                membership[g, a, b] = membership[g, b, a] = 1
        frequency = membership.sum(0)
        hard = membership / frequency.clamp_min(1)
        self.register_buffer("support", frequency > 0)
        self.register_buffer("hard_route", hard)
        self.register_buffer("start", .5 * (hard.sum(2).T.contiguous() + .5).log())
        self.variable_score = nn.Parameter(self.start.clone())
        bias = torch.zeros_like(membership)
        pair_scores = torch.tensor(evidence["log_gain"], dtype=bias.dtype)
        if pair_scores.shape != (len(selected), count) or not pair_scores.isfinite().all():
            raise ValueError("Invalid historical evidence")
        for (i, j), score in zip(evidence["pairs"], pair_scores):
            a, b = index[i], index[j]
            bias[:, a, b] = bias[:, b, a] = score
        self.register_buffer("memory_evidence", bias)
        self.register_buffer("group_prior", membership * math.log(2))
        self.extra_pairs = sorted(allowed - selected)
        local = torch.tensor([(index[i], index[j]) for i, j in self.extra_pairs],
                             dtype=torch.long).reshape(-1, 2)
        self.register_buffer("extra_indices", local)
        self.admission = nn.Parameter(torch.full((len(local),), -math.log(count)))
        self.use_prior = True
        self.use_extra = True

    def routing(self):
        endpoint = self.variable_score
        logits = (endpoint[:, None] + endpoint[None, :]).permute(2, 0, 1) + self.memory_evidence
        if self.use_prior:
            logits = logits + self.group_prior
        mass = self.support.to(logits.dtype)
        if self.use_extra and self.extra_pairs:
            i, j = self.extra_indices.T
            gates = self.admission.sigmoid()
            mass[i, j] = gates
            mass[j, i] = gates
        return logits.softmax(0) * mass
