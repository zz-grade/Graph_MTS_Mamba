"""UEA 271-21 + 271-46. Run from joint_ssm_273 with python -m cluster271_21_46.run."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import sklearn
import torch

from helpers import state_hash
from frozen271.model271 import restore, trainable
from .data import DESIGNS, fitting_data, normalized, score, values
from .model_pair import BACKBONES, Reconstruction, View, features
from .readout import Centers, fit_pair
from .train import SEED, fit_model, mask_for, masked_loss


def dump(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_state(path, weights):
    with path.open("xb") as f:
        torch.save(weights, f)


def check(kind, name, root):
    """One forward and gradient check per branch, without optimizing or scoring."""
    spec = DESIGNS[name]
    x = torch.as_tensor(fitting_data(root, name)[0][:3], device="cuda")
    core = Reconstruction(kind, spec["nvar"]).cuda().eval()
    h = state_hash(core.state_dict())
    for arm in ("21", "46"):
        net = View(core, spec, arm)
        # Compare the very same frozen module on both paths, including its input.
        inputs = []
        hook = core.seq.register_forward_pre_hook(lambda m, args: inputs.append(args[0]))
        try:
            with torch.no_grad():
                baseline, graph = core(x), net(x)
        finally:
            hook.remove()
        torch.testing.assert_close(inputs[0], inputs[1], rtol=0.0, atol=0.0)
        torch.testing.assert_close(graph, baseline, rtol=0.0, atol=0.0)
        net.train()
        loss = masked_loss(net, x, mask_for(x, SEED * 1000 + 1))
        loss.backward()
        for key, p in net.named_parameters():
            if p.requires_grad != (p.grad is not None):
                raise RuntimeError(f"Gradient boundary at {key}")
            if p.grad is not None and not torch.isfinite(p.grad).all():
                raise ValueError(f"Non-finite gradient at {key}")
        if not net.read_pair.weight.grad[:, 128:].count_nonzero():
            raise ValueError("No gradient on current output")
        if arm == "46" and not net.graph.reader.output.weight.grad.count_nonzero():
            raise ValueError("No gradient on historical output")
        if h != state_hash(core.state_dict()):
            raise RuntimeError("Backbone changed")
        print(kind, name, arm, "OK", state_hash(trainable(net)), flush=True)


def fit(kind, name, root, folder):
    spec = DESIGNS[name]
    a, v, ids, mean, std = fitting_data(root, name)
    x, val = (torch.as_tensor(z, device="cuda") for z in (a, v))
    folder.mkdir(parents=True, exist_ok=False)
    core = Reconstruction(kind, spec["nvar"]).cuda()
    weights, pure = fit_model(core, x, val)
    save_state(folder / "pure.pt", weights)
    dump(folder / "pure.json", pure)
    frozen_hash = state_hash(core.state_dict())
    views = {}
    for arm in ("21", "46"):
        net = View(core, spec, arm)
        weights, result = fit_model(net, x, val)
        if not np.isclose(result["initial_mse"], pure["val_mse"], rtol=2e-6, atol=1e-6):
            raise RuntimeError("Initial graph did not match pure reconstruction")
        if state_hash(core.state_dict()) != frozen_hash:
            raise RuntimeError("Frozen backbone changed")
        result["pure_best"] = pure["best"]
        save_state(folder / f"{arm}.pt", weights)
        dump(folder / f"{arm}.json", result)
        views[arm] = features(net, x)
        del net
    centers, selection = fit_pair(
        views["21"], views["46"], ids21=ids, ids46=ids, k=spec["public_k"], seed=SEED
    )
    centers.save(folder / "centers.npz")
    files = {key: sha(folder / key) for key in ("pure.pt", "46.pt", "centers.npz")}
    dump(
        folder / "deploy.json",
        dict(
            seed=SEED,
            kind=kind,
            dataset=name,
            design=spec,
            selection=selection,
            mean=mean.tolist(),
            std=std.tolist(),
            files=files,
            frozen_hash=frozen_hash,
            versions=dict(
                python=platform.python_version(),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(),
                numpy=np.__version__,
                sklearn=sklearn.__version__,
            ),
        ),
    )
    print(kind, name, selection, flush=True)


def load_deploy(kind, name, folder):
    cfg = json.loads((folder / "deploy.json").read_text(encoding="utf-8"))
    if (cfg["kind"], cfg["dataset"], cfg["design"], cfg["seed"]) != (
        kind,
        name,
        DESIGNS[name],
        SEED,
    ):
        raise ValueError("Model and requested design differ")
    for key in ("pure.pt", "46.pt", "centers.npz"):
        if sha(folder / key) != cfg["files"][key]:
            raise ValueError(f"Deployment file changed: {key}")
    core = Reconstruction(kind, DESIGNS[name]["nvar"]).cuda()
    restore(core, torch.load(folder / "pure.pt", map_location="cpu", weights_only=True))
    if state_hash(core.state_dict()) != cfg["frozen_hash"]:
        raise RuntimeError("Backbone or positional buffer differs from fit")
    net = View(core, DESIGNS[name], "46")
    restore(net, torch.load(folder / "46.pt", map_location="cpu", weights_only=True))
    return net.eval(), Centers.load(folder / "centers.npz"), cfg


def predict(kind, name, root, folder):
    net, centers, cfg = load_deploy(kind, name, folder)
    z = normalized(values(root, name, "test"), cfg["mean"], cfg["std"])
    pred = centers.predict(features(net, torch.as_tensor(z, device="cuda")))
    with (folder / "assignments.npy").open("xb") as f:
        np.save(f, pred, allow_pickle=False)
    print(kind, name, "assignments", len(pred), flush=True)


def evaluate(kind, name, root, folder):
    path = folder / "assignments.npy"
    result = score(root, name, np.load(path, allow_pickle=False))
    dump(
        folder / "metrics.json",
        dict(backbone=kind, dataset=name, seed=SEED, prediction_sha256=sha(path), **result),
    )
    print(kind, name, result, flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("check", "fit", "predict", "score"))
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--backbone", choices=(*BACKBONES, "all"), required=True)
    p.add_argument("--dataset", choices=(*DESIGNS, "all"), required=True)
    args = p.parse_args()
    if args.stage != "check" and args.out is None:
        p.error("--out is required for fit, predict and score")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if args.stage != "score" and not torch.cuda.is_available():
        p.error("This reconstruction protocol requires CUDA")
    kinds = BACKBONES if args.backbone == "all" else [args.backbone]
    names = DESIGNS if args.dataset == "all" else [args.dataset]
    rows = []
    for kind in kinds:
        for name in names:
            if args.stage == "check":
                check(kind, name, args.data_root)
                continue
            folder = args.out / kind / name
            if args.stage == "score":
                rows.append(evaluate(kind, name, args.data_root, folder))
            elif args.stage == "fit":
                fit(kind, name, args.data_root, folder)
            else:
                predict(kind, name, args.data_root, folder)
    if rows:
        print("Mean", len(rows), {m: float(np.mean([r[m] for r in rows])) for m in rows[0]})


if __name__ == "__main__":
    main()
