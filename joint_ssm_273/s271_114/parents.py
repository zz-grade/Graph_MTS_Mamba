"""Reuse 102 from the 106 reference package. No 105/106 memory is instantiated."""
if "." in __package__:
    from ..s271_106.s271_102 import S271102, _AddressedInput, _GraphView
    from ..s271_91.block import EdgeInput
else:
    from s271_106.s271_102 import S271102, _AddressedInput, _GraphView
    from s271_91.block import EdgeInput
