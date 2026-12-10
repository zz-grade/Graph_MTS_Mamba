import hashlib, json, torch, random, numpy as np
def reset(seed=2021):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def state_hash(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        if torch.is_tensor(value):
            h.update(str((tuple(value.shape), str(value.dtype))).encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        else: h.update(digest(value).encode())
    return h.hexdigest()

def capture_rng():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]; np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["torch_cuda"]:
        if not torch.cuda.is_available(): raise RuntimeError("CUDA RNG checkpoint cannot resume without CUDA")
        torch.cuda.set_rng_state_all([value.cpu() for value in state["torch_cuda"]])
