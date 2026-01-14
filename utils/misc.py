import os
import time
import json
import random
import hashlib
from typing import List, Tuple, Dict
import numpy as np
import torch


IMG_EXT_DEFAULT = ("jpg", "jpeg", "png", "bmp", "webp")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def list_images(root: str, extensions: List[str] | None = None) -> List[str]:
    exts = tuple((extensions or list(IMG_EXT_DEFAULT)))
    exts = tuple(e.lower().lstrip(".") for e in exts)
    paths = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            ext = fn.split(".")[-1].lower()
            if ext in exts:
                paths.append(os.path.join(dirpath, fn))
    paths.sort()
    return paths


def dataset_signature(paths: List[str]) -> str:
    h = hashlib.sha1()
    for p in paths:
        try:
            st = os.stat(p)
            h.update(p.encode("utf-8", "ignore"))
            h.update(str(st.st_size).encode())
            h.update(str(int(st.st_mtime)).encode())
        except FileNotFoundError:
            continue
    return h.hexdigest()[:12]


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def save_json(obj: Dict, path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def now_str():
    return time.strftime("%Y%m%d-%H%M%S")


def get_rng_state() -> Dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    return state


def set_rng_state(state: Dict):
    random.setstate(tuple(state["python"]))
    np.random.set_state(tuple(state["numpy"]))
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("torch_cuda") is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])