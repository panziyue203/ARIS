"""One-time builder: decode all face crops into a uint8 memmap cache.

Output:
  <cache_dir>/frames_128.npy   np.memmap uint8 [N,128,128,3]
  <cache_dir>/meta.json        video -> base row + frame_idx list

Rows follow the same video/frame order as the manifest (excluding the
mixed-state videos), so the training dataset can slice rows directly.
"""
import csv
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

cv2.setNumThreads(16)

DATA_ROOT = "/home/pzy/fatigue_distraction_fusion"
CACHE_DIR = sys.argv[1] if len(sys.argv) > 1 else "/home/pzy/gtfnet_cache"
SIZE = 128

MIXED_EXCLUDE = ("talking&yawning",)


def state_of(video_id):
    s = video_id.split("-")[-1].lower()
    return {"normal": "Normal", "talking": "Talking", "yawning": "Yawning"}.get(s)


def main():
    manifest = os.path.join(DATA_ROOT, "manifests", "yawndd_face_seq30_manifest.csv")
    videos = defaultdict(list)
    with open(manifest, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {n: i for i, n in enumerate(header)}
        for r in reader:
            vid = r[idx["video_id"]]
            if state_of(vid) is None:
                continue
            try:
                fi = int(r[idx["frame_idx"]])
            except ValueError:
                continue
            crop = r[idx["crop_path"]].strip()
            if not crop:
                continue
            if not os.path.isabs(crop):
                crop = os.path.join(DATA_ROOT, crop)
            videos[vid].append((fi, crop))

    vids = sorted(videos)
    meta = {"size": SIZE, "videos": {}}
    total = sum(len(v) for v in videos.values())
    print("total frames:", total, flush=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    mm = np.memmap(os.path.join(CACHE_DIR, "frames_%d.npy" % SIZE),
                   dtype=np.uint8, mode="w+", shape=(total, SIZE, SIZE, 3))
    row = 0
    for vid in vids:
        frames = sorted(videos[vid])
        base = row
        for fi, path in frames:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
            mm[row] = img
            row += 1
        meta["videos"][vid] = {"base": base,
                               "frame_idx": [f[0] for f in frames]}
        if base % 40 == 0 or row == total:
            print("decoded %d/%d" % (row, total), flush=True)
    assert row == total
    mm.flush()
    with open(os.path.join(CACHE_DIR, "meta.json"), "w") as f:
        json.dump(meta, f)
    print("cache done:", CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
