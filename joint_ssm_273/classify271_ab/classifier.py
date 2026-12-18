"""Attach the two 271 passes to the existing supervised five-backbone classifier."""
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from frozen271 import model271 as original
from helpers import state_hash
from classify271_ab.relation import Relation


class ClassifierAB(original.Frozen271):
    def __init__(self, parent, groups, arm, joint):
        nn.Module.__init__(self)
        self.joint = joint
        self.embedding = parent.embedding.requires_grad_(joint)
        self.native = parent.native.requires_grad_(joint)
        self.read_pair = parent.read_pair
        self.member_width = parent.member_width
        self.graph_width = Relation.width
        conv = self.embedding.value_embedding.tokenConv
        # As in the clustering implementation, preserve all original 32-column
        # blocks, then interleave the new second read by (group, variable).
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2712000 + 2021)
            self.graph = Relation(parent.graph, groups, arm).to(conv.weight)
            by_row = {pair: i for i, pair in enumerate(self.graph.rows)}
            self.memberships = [[by_row[g, i] for g in row]
                                for i, row in enumerate(parent.memberships)]
            self.outputs = nn.ModuleDict()
            for var, port in parent.outputs.items():
                n = len(parent.memberships[int(var)])
                if (port.in_features, port.out_features) != (n * 32, 128):
                    raise ValueError("Unexpected 271 port dimensions")
                extra = nn.Linear(n * 32, 128, bias=False)
                both = nn.Linear(n * 64, 128, bias=False).to(conv.weight)
                with torch.no_grad():
                    w = both.weight.view(128, n, 64)
                    w[:, :, :32].copy_(port.weight.view(128, n, 32))
                    w[:, :, 32:].copy_(extra.weight.view(128, n, 32))
                self.outputs[var] = both
        if hasattr(parent, "fanins"):
            original.enable(self)
        self.eval()

    def train(self, mode=True):
        nn.Module.train(self, mode)
        if not self.joint:
            self.embedding.eval()
            self.native.eval()
        return self

    def forward(self, x, valid, *_):
        states = self.graph(x, valid, self.embedding.value_embedding.tokenConv)
        return self.main_logits(x, valid, states)

    def base_hash(self):
        return state_hash({**self.native.state_dict(),
                           **{"embedding." + k: v for k, v in self.embedding.state_dict().items()}})


def build(cfg, spec, arm, mode, pure=None):
    """Validate native and original 271 initialization before extending the graph."""
    if mode not in ("joint", "frozen") or (mode == "joint") != (pure is None):
        raise ValueError("Joint uses the initial backbone. Frozen requires a verified pure checkpoint.")
    native = original.backbone(cfg, spec["kind"])
    if arm == "pure":
        if pure is not None:
            raise ValueError("Frozen mode only consumes an existing Pure")
        return native
    if pure is not None:
        if pure.keys() == native.state_dict().keys():
            native.load_state_dict(pure, strict=True)
        else:
            original.restore(native, pure)
    initial = state_hash(native.state_dict())
    parent = original.attach(native, cfg["members"], spec)
    model = ClassifierAB(parent, cfg["members"], arm, mode == "joint")
    if model.base_hash() != initial or model.read_pair.weight[:, 128:].count_nonzero():
        raise RuntimeError("Attaching the branch changed the starting classifier")
    for name, p in model.named_parameters():
        if p.requires_grad != (model.joint or name.startswith(("graph.", "outputs.", "read_pair."))):
            raise RuntimeError("Incorrect trainable set: " + name)
    return model


def shared_hash(net):
    """A, B and their optional parent differ at initialization only by these two matrices."""
    extra = {"graph.edge_map2", "graph.edge_map3"}
    return state_hash({k: v for k, v in net.named_parameters() if k not in extra})
