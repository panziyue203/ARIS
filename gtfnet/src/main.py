"""Entry point: python src/main.py --model gtfnet --seed 0 --out results/gtfnet_s0"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_windows, YawDDWindowDataset, video_index_map
from models import GTFNet
from engine import train_and_eval


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default="/home/pzy/fatigue_distraction_fusion")
    p.add_argument("--model", default="gtfnet")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--T", type=int, default=30)
    p.add_argument("--stride-train", type=int, default=15)
    p.add_argument("--stride-eval", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=24)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--img-size", type=int, default=128)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--geo-slice", default="full", choices=["full", "ear", "earmar"])
    p.add_argument("--limit-videos", type=int, default=0)
    p.add_argument("--cache-dir", default="/home/pzy/gtfnet_cache")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_cache = args.cache_dir and os.path.exists(
        os.path.join(args.cache_dir, "meta.json"))
    windows, stats = build_windows(args.data_root, args.T, args.stride_train,
                                   args.stride_eval, args.limit_videos,
                                   cache_dir=args.cache_dir if use_cache else None)
    print("data stats:", json.dumps(stats), flush=True)
    for sp in ("train", "val", "test"):
        labels = [w["label"] for w in windows[sp]]
        print("%s windows=%d labels=%s" % (sp, len(labels), str(sorted(labels.count(x) for x in set(labels)))), flush=True)

    video_map = {}
    for sp in ("train", "val", "test"):
        for k, v in video_index_map(windows[sp]).items():
            video_map[k] = v + len(video_map)
    datasets = {
        sp: YawDDWindowDataset(windows[sp], args.img_size, train=(sp == "train"),
                              video_map=video_map,
                              cache_dir=args.cache_dir if use_cache else None)
        for sp in ("train", "val", "test")
    }
    model = GTFNet(args.model, pretrained=not args.no_pretrained, T=args.T,
                   geo_slice=args.geo_slice)
    print("params:", sum(q.numel() for q in model.parameters()), flush=True)

    if args.smoke:
        # 1 forward/backward on tiny subset
        from torch.utils.data import DataLoader, Subset
        sub = Subset(datasets["train"], list(range(min(4, len(datasets["train"])))))
        loader = DataLoader(sub, batch_size=2, num_workers=2)
        model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
        model.train()
        for batch in loader:
            frames = batch["frames"].to(device)
            geo = batch["geo"].to(device)
            y = batch["label"].to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(frames, geo)
                loss = torch.nn.functional.cross_entropy(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            print("smoke step ok, loss=", float(loss), flush=True)
        model.eval()
        with torch.no_grad():
            batch = next(iter(DataLoader(sub, batch_size=2)))
            logits = model(batch["frames"].to(device), batch["geo"].to(device))
            print("smoke eval logits:", logits.shape, flush=True)
        print("smoke done", flush=True)
        return

    result = train_and_eval(args, model, datasets["train"], datasets["val"],
                            datasets["test"], device)
    print("final:", json.dumps(result)[:400], flush=True)


if __name__ == "__main__":
    main()
