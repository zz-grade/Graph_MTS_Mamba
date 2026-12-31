"""271-135 classification, reconstruction and forecasting with learned in-degree."""
from .block import S271135
if "." in __package__:
    from ..s271_134 import classification_prior, dcca_prior
else:
    from s271_134 import classification_prior, dcca_prior

__all__ = ["S271135", "classification_prior", "dcca_prior"]
