"""Imports for both package entry points. Keep the baseline alias pinned to 91."""
if "." in __package__:
    from ..s271_76_base.block import D, R, prefix
    from ..s271_91.block import EdgeInput, S27191
    from ..s271_91.t24 import T24, mlp
else:
    from s271_76_base.block import D, R, prefix
    from s271_91.block import EdgeInput, S27191
    from s271_91.t24 import T24, mlp

CURRENT_STRUCTURE = "S271-91"
RelationMemory = S27191
