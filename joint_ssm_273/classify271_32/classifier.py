"""One supervised adapter. Same parent as A3, with 271-32 member history."""
from classify271_ab.classifier import ClassifierAB, ROOT, original, state_hash
from classify271_a3.classifier import ClassifierA3, shared_hash
from classify271_a3.classifier import build as build_reference
from classify271_32.memory import PacedRelation

ARMS = ("pure", "a_r2", "paced")


class Classifier32(ClassifierA3):
    def __init__(self, parent, groups, joint, span):
        super().__init__(parent, groups, "a_r2", joint)
        before = sum(p.numel() for p in self.graph.parameters())
        self.graph = PacedRelation(self.graph, span)
        if sum(p.numel() for p in self.graph.parameters()) - before != 5184:
            raise RuntimeError("Expected exactly 5,184 new graph parameters")
        self.arm = "paced"
        self.eval()

    def forward(self, x, valid, *_):
        # A3.forward extracts two fields directly. Call the complete graph here.
        return ClassifierAB.forward(self, x, valid)


def build(cfg, spec, arm, mode, pure=None):
    if arm not in ARMS:
        raise ValueError(f"Unknown arm: {arm}")
    if arm != "paced":
        return build_reference(cfg, spec, arm, mode, pure)
    if mode not in ("joint", "frozen") or (mode == "joint") != (pure is None):
        raise ValueError("Joint uses the initial backbone. Frozen requires a verified pure checkpoint.")
    native = original.backbone(cfg, spec["kind"])
    if pure is not None:
        if pure.keys() == native.state_dict().keys():
            native.load_state_dict(pure, strict=True)
        else:
            original.restore(native, pure)
    initial = state_hash(native.state_dict())
    parent = original.attach(native, cfg["members"], spec)
    model = Classifier32(parent, cfg["members"], mode == "joint", cfg["model"]["seq_len"])
    if model.base_hash() != initial or model.read_pair.weight[:, 128:].count_nonzero():
        raise RuntimeError("Attaching the branch changed the starting classifier")
    for name, p in model.named_parameters():
        if p.requires_grad != (model.joint or name.startswith(("graph.", "outputs.", "read_pair."))):
            raise RuntimeError("Incorrect trainable set: " + name)
    return model
