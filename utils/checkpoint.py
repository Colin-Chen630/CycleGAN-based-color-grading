import os
import glob
import torch
import numpy as np
from typing import Dict, Any, Optional


def save_checkpoint(path: str, payload: Dict[str, Any]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(payload, path)


def find_latest_ckpt(exp_dir: str) -> Optional[str]:
    pats = [
        os.path.join(exp_dir, "checkpoints", "step_*.pt"),
        os.path.join(exp_dir, "checkpoints", "latest.pt"),
    ]
    cands = []
    for pat in pats:
        cands += glob.glob(pat)
    if not cands:
        return None

    latest = os.path.join(exp_dir, "checkpoints", "latest.pt")
    if latest in cands:
        return latest

    def step_key(p: str):
        base = os.path.basename(p)
        if base.startswith("step_") and base.endswith(".pt"):
            s = base[len("step_"):-3]
            try:
                return int(s)
            except:
                return -1
        return -1

    cands.sort(key=step_key)
    return cands[-1]


def load_checkpoint(path: str, map_location="cpu") -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)
