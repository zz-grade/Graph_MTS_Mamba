"""CPU smoke test from repository root. Uses the 102 synthetic core, no training."""
import torch
from . import S271135, classification_prior, dcca_prior

if "." in __package__:
    from ..s271_106.test_s271_102 import core
else:
    from s271_106.test_s271_102 import core


def main():
    torch.set_num_threads(1)
    torch.manual_seed(2021)
    train = torch.randn(3, 32, 5)
    rho = classification_prior(train, [30, 32, 31])
    x = torch.randn(2, 11, 5)
    for task in ("classification", "reconstruction", "forecast"):
        prior = rho if task == "classification" else dcca_prior(train[0])
        model = S271135(core(), prior, task=task).eval()
        with torch.no_grad():
            out = model(x)
            torch.testing.assert_close(out, model.direct(x), atol=0, rtol=0)
            route, _ = model.inspect_graph(x)
            degree = route.degree
            assert torch.equal(degree, (route.weights > 0).sum(-1))
            assert not degree[:, 0].any() and degree.max() < x.size(-1)
        print(task, tuple(out.shape), "max incoming =", degree.max().item())


if __name__ == "__main__":
    main()
