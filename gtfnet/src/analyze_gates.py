"""Gate behavior analysis on yawning test windows -> gate_analysis.json.

Runs the trained GTF-Net over test windows of Yawning videos and records
per-timestep mean gate value z (share of appearance) together with the
EAR/MAR series, for the paper's qualitative gate figure.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_windows, YawDDWindowDataset, CLASSES
from models import GTFNet

DATA_ROOT = "/home/pzy/fatigue_distraction_fusion"
CACHE_DIR = "/home/pzy/gtfnet_cache"
CKPT = sys.argv[1] if len(sys.argv) > 1 else "results/gtfnet_s0/best.pt"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/gate_analysis.json"
T = 30
MAX_WINDOWS = 80


def main():
    device = torch.device("cuda")
    windows, _ = build_windows(DATA_ROOT, T, 30, 30, cache_dir=CACHE_DIR)
    test = [w for w in windows["test"] if w["label"] == CLASSES.index("Yawning")]
    test = test[:MAX_WINDOWS]
    ds = YawDDWindowDataset(test, 128, train=False, video_map=None, cache_dir=CACHE_DIR)
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=8, num_workers=4)

    model = GTFNet("gtfnet", T=T).to(device)
    ck = torch.load(CKPT, map_location=device, weights_only=True)
    model.load_state_dict(ck["model"])
    model.eval()

    z_all, geo_all = [], []
    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            geo = batch["geo"].to(device)
            z = model.gate_values(frames, geo)  # [B,T,d]
            z_mean = z.mean(dim=-1).cpu().numpy()  # [B,T] share of appearance
            z_all.append(z_mean)
            geo_all.append(batch["geo"].numpy())
    z_all = np.concatenate(z_all)          # [N,T]
    geo_all = np.concatenate(geo_all)      # [N,T,3]

    out = {
        "n_windows": int(z_all.shape[0]),
        "T": T,
        "z_mean": z_all.mean(0).tolist(),           # mean gate (appearance share)
        "z_std": z_all.std(0).tolist(),
        "ear_mean": geo_all[..., 0].mean(0).tolist(),
        "mar_mean": geo_all[..., 1].mean(0).tolist(),
        "examples": [
            {"z": z_all[i].tolist(), "ear": geo_all[i, :, 0].tolist(),
             "mar": geo_all[i, :, 1].tolist()}
            for i in range(min(6, z_all.shape[0]))
        ],
    }
    with open(OUT, "w") as f:
        json.dump(out, f)
    print("wrote", OUT, "windows:", out["n_windows"], flush=True)


if __name__ == "__main__":
    main()
