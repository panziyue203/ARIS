"""Training / evaluation engine with metrics, early stopping and result I/O."""
import json
import os
import time
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


def classification_metrics(labels, preds, num_classes):
    labels = np.asarray(labels)
    preds = np.asarray(preds)
    acc = float((labels == preds).mean())
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for lt, pt in zip(labels, preds):
        cm[int(lt), int(pt)] += 1
    per_class = {}
    f1s = []
    for c in range(num_classes):
        tp = float(cm[c, c])
        fp = float(cm[:, c].sum() - tp)
        fn = float(cm[c, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * p * r / (p + r) if p + r > 0 else 0.0
        f1s.append(f1)
        per_class[str(c)] = {"precision": p, "recall": r, "f1": f1, "support": int(cm[c].sum())}
    return {
        "acc": acc,
        "macro_f1": float(np.mean(f1s)),
        "confusion": cm.tolist(),
        "per_class": per_class,
    }


def video_vote_metrics(video_ids, labels, preds, num_classes):
    votes = defaultdict(list)
    for v, y, p in zip(video_ids, labels, preds):
        votes[v].append((y, p))
    v_acc = 0.0
    v_f1s = []
    vcm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for v, pairs in votes.items():
        y = pairs[0][0]
        ps = [p for _, p in pairs]
        p = Counter(ps).most_common(1)[0][0]
        vcm[int(y), int(p)] += 1
        v_acc += float(y == p)
    v_acc /= max(len(votes), 1)
    for c in range(num_classes):
        tp = float(vcm[c, c])
        fp = float(vcm[:, c].sum() - tp)
        fn = float(vcm[c, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        v_f1s.append(2 * p * r / (p + r) if p + r > 0 else 0.0)
    return {"video_acc": float(v_acc), "video_macro_f1": float(np.mean(v_f1s)),
            "video_confusion": vcm.tolist(), "num_videos": len(votes)}


def make_class_weights(labels, num_classes):
    counts = Counter(int(x) for x in labels)
    total = sum(counts.values())
    w = torch.ones(num_classes)
    for c in range(num_classes):
        n = counts.get(c, 0)
        w[c] = total / (num_classes * max(n, 1))
    return w


def run_epoch(model, loader, device, optimizer=None, scaler=None, class_weight=None,
              label_names=None):
    train = optimizer is not None
    model.train() if train else model.eval()
    preds_all, labels_all, vids_all = [], [], []
    total_loss, steps = 0.0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True)
            geo = batch["geo"].to(device, non_blocking=True)
            y = batch["label"].to(device, non_blocking=True)
            vid = batch["video_idx"]
            amp_dtype = torch.bfloat16
            with torch.autocast("cuda", dtype=amp_dtype, enabled=train):
                logits = model(frames, geo)
                if class_weight is not None and train:
                    cw = class_weight.to(device)
                else:
                    cw = None
                loss = F.cross_entropy(logits, y, weight=cw, label_smoothing=0.05)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            total_loss += float(loss.detach())
            steps += 1
            preds_all.extend(logits.argmax(1).cpu().tolist())
            labels_all.extend(y.cpu().tolist())
            vids_all.extend(vid.tolist())
    m = classification_metrics(labels_all, preds_all, 3)
    m["loss"] = total_loss / max(steps, 1)
    return m, preds_all, labels_all, vids_all


def benchmark_latency(model, device, T, img=128, geo=3, iters=50):
    model.eval()
    f = torch.zeros(1, T, 3, img, img, device=device)
    g = torch.zeros(1, T, geo, device=device)
    with torch.no_grad():
        for _ in range(10):
            model(f, g)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(iters):
            model(f, g)
        torch.cuda.synchronize()
    ms = (time.time() - t0) / iters * 1000
    return {"window_ms": ms, "fps_frames": ms and (1000.0 / ms) * T}


def train_and_eval(args, model, train_set, val_set, test_set, device):
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    common = dict(batch_size=args.batch_size, num_workers=args.workers,
                  pin_memory=True, persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_set, shuffle=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, **common)

    model.to(device)
    cw = make_class_weights(train_set.get_labels(), 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    iters_per_epoch = len(train_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * iters_per_epoch)
    scaler = None  # bf16 autocast needs no scaler

    history = []
    best = {"val_macro_f1": -1.0, "epoch": -1}
    patience_left = args.patience
    for epoch in range(1, args.epochs + 1):
        tr, _, _, _ = run_epoch(model, train_loader, device, optimizer, scaler, cw)
        for _ in range(iters_per_epoch):
            sched.step()
        va, _, _, _ = run_epoch(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": tr["loss"], "train_acc": tr["acc"],
                        "train_macro_f1": tr["macro_f1"], "val_loss": va["loss"],
                        "val_acc": va["acc"], "val_macro_f1": va["macro_f1"]})
        print(json.dumps(history[-1]), flush=True)
        with open(os.path.join(out_dir, "history.jsonl"), "a") as f:
            f.write(json.dumps(history[-1]) + "\n")
        if va["macro_f1"] > best["val_macro_f1"]:
            best = {"val_macro_f1": va["macro_f1"], "epoch": epoch}
            torch.save({"model": model.state_dict(), "epoch": epoch},
                       os.path.join(out_dir, "best.pt"))
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("early stop at epoch", epoch, flush=True)
                break

    # restore best and evaluate test
    ckpt = torch.load(os.path.join(out_dir, "best.pt"), map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model"])
    te, tp, tl, tv = run_epoch(model, test_loader, device)
    video_map = test_set.video_map
    inv_map = {i: v for v, i in video_map.items()}
    vid_names = [inv_map[i] for i in tv]
    vm = video_vote_metrics(vid_names, tl, tp, 3)
    result = {
        "model": args.model,
        "seed": args.seed,
        "T": args.T,
        "best_epoch": best["epoch"],
        "val_macro_f1": best["val_macro_f1"],
        "test": te,
        "test_video": vm,
    }
    if args.model == "gtfnet":
        result["latency"] = benchmark_latency(model, device, args.T)
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(out_dir, "test_predictions.csv"), "w") as f:
        f.write("video_id,label,pred\n")
        for v, y, p in zip(vid_names, tl, tp):
            f.write("%s,%d,%d\n" % (v, y, p))
    print(json.dumps({"test_acc": te["acc"], "test_macro_f1": te["macro_f1"],
                      "video_acc": vm["video_acc"]}), flush=True)
    return result
