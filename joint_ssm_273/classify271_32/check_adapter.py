"""Run the supervised adapter on synthetic tensors only. No training or test data."""
import argparse
import gc
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from classify271_32.classifier import ROOT, build, shared_hash
from classify271_32.train import CORES, read, digest, source_hash


def check(cfg, spec, exercise):
    pure = build(cfg, spec, "pure", "joint").eval()
    start = pure.state_dict()
    count = 0
    for mode in ("joint", "frozen"):
        # This is a synthetic wiring test. Never use these initial weights as
        # a frozen baseline for a real experiment.
        pure.requires_grad_(mode == "joint")
        weights = start if mode == "frozen" else None
        reference = build(cfg, spec, "a_r2", mode, weights)
        init = shared_hash(reference)
        params = sum(p.numel() for p in reference.parameters())
        del reference
        model = build(cfg, spec, "paced", mode, weights)
        assert init == shared_hash(model)
        assert sum(p.numel() for p in model.parameters()) == params + 5184
        if exercise:
            dims = cfg["model"]
            x = torch.randn(2, dims["seq_len"], dims["enc_in"], device="cuda")
            mask = torch.ones_like(x[..., 0])
            with torch.no_grad():
                aligned = []
                hook = model.native.register_forward_pre_hook(lambda _, a: aligned.append(a[0]))
                prediction = model(x, mask)
                hook.remove()
                baseline = pure(x, mask)
                # The graph update must be bitwise zero before entering the SSM.
                torch.testing.assert_close(aligned[0], pure.embedding(x), rtol=0, atol=0)
                err = (prediction - baseline).abs().max().item()
                print("zero read", spec["kind"], mode, "max logit difference", err, flush=True)
                torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
                model.read_pair.weight[:, 128:].normal_(0, .01)
            model.train()
            assert model.embedding.training == model.native.training == (mode == "joint")
            loss = model(x, mask).square().mean()
            loss.backward()
            for name, p in model.named_parameters():
                if not p.requires_grad:
                    assert p.grad is None, name
                else:
                    assert p.grad is not None and p.grad.isfinite().all(), name
                    if name.startswith("graph."):
                        assert p.grad.abs().sum() > 0, name
        count += 1
        del model
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-initials", action="store_true",
                        help="Also check initial weights for all archived nonempty graphs.")
    args = parser.parse_args()
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Use normal Python, CUDA and the pinned environment.")
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    specs = read(ROOT / "frozen271/archive.json")
    print("source", source_hash(), flush=True)
    datasets = read(ROOT / "configs/uea30.json") if args.all_initials else ["RacketSports"]
    total = 0
    for name in datasets:
        cfg = read(ROOT / "configs" / (name + ".json"))
        if not cfg["members"]:
            assert name == "Libras"
            print("Libras: no graph, Pure only")
            continue
        for core in CORES:
            spec = specs[name + "/" + core]
            assert digest(cfg) == spec["config"] and core == spec["kind"]
            total += check(cfg, spec, name == "RacketSports")
            gc.collect()
            torch.cuda.empty_cache()
        print(name, "checked", total, "model/mode combinations", flush=True)


if __name__ == "__main__":
    main()
