"""A3 and four paired ablations on the supervised 271 classifier."""
import torch
from classify271_ab.classifier import ClassifierAB, ROOT, original, state_hash
from classify271_ab.classifier import shared_hash as parent_hash
from classify271_a3.writeback import install, features, residual


class ClassifierA3(ClassifierAB):
    def __init__(self, parent, groups, arm, joint):
        super().__init__(parent, groups, "raw", joint)
        self.common_initial = parent_hash(self)
        install(self, arm, groups)
        self.eval()

    def forward(self, x, valid, *_):
        z1, r2 = features(self.graph, x, valid, self.embedding.value_embedding.tokenConv)
        if self.arm == "a_r2":
            z2 = self.graph.project2(r2.index_select(2, self.graph.which_group))
            return self.main_logits(x, valid, torch.cat((z1, z2), -1))
        value = self.embedding.value_embedding(x) + residual(self, z1, r2)
        tokens = self.embedding.dropout(value + self.embedding.position_embedding(x))
        return self.native(tokens, valid, None, None)


def shared_hash(net):
    """The common initialized A3 parent, before installing the arm-specific read."""
    return net.common_initial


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
    model = ClassifierA3(parent, cfg["members"], arm, mode == "joint")
    if model.base_hash() != initial or model.read_pair.weight[:, 128:].count_nonzero():
        raise RuntimeError("Attaching the branch changed the starting classifier")
    for name, p in model.named_parameters():
        if p.requires_grad != (model.joint or name.startswith(("graph.", "outputs.", "read_pair."))):
            raise RuntimeError("Incorrect trainable set: " + name)
    return model


