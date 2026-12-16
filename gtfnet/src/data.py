"""Window dataset for YawDD built from the precomputed seq30 face-crop cache.

Manifest: <data_root>/manifests/yawndd_face_seq30_manifest.csv
Columns: split,subject_id,label_name,label_id,video_id,source_video_id,frame_idx,
         path,crop_path,feature_path,ear,mar,mar_minus_ear,landmark_valid,...

Label policy: class is derived from the OFFICIAL video-level suffix of video_id
(Normal / Talking / Yawning), independent of the manifest's label columns.
"""
import csv
import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # avoid thread explosion inside DataLoader workers

IMG_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMG_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSES = ("Normal", "Talking", "Yawning")


def load_manifest(manifest_path):
    rows = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        idx = {name: i for i, name in enumerate(header)}
        for r in reader:
            rows.append(r)
    return header, idx, rows


def state_from_video_id(video_id):
    """Return class name or None for excluded mixed states.

    The official YawDD release contains a small number of videos with the
    ambiguous mixed label 'Talking&Yawning'. The 3-class protocol excludes
    them (disclosed in the paper); we do not guess a single class.
    """
    state = video_id.split("-")[-1].lower()
    state = {"normal": "Normal", "talking": "Talking", "yawning": "Yawning"}.get(state)
    return state


def build_windows(data_root, T, stride_train, stride_eval, limit_videos=0,
                  cache_dir=None):
    """Returns dict split -> list of window dicts.

    cache_dir: if given (containing frames_128.npy + meta.json from
    build_cache.py), windows reference memmap rows instead of JPEG paths.
    """
    manifest = os.path.join(data_root, "manifests", "yawndd_face_seq30_manifest.csv")
    _, idx, rows = load_manifest(manifest)

    videos = defaultdict(list)
    splits = {}
    subjects = {}
    for r in rows:
        vid = r[idx["video_id"]]
        try:
            frame_idx = int(r[idx["frame_idx"]])
        except ValueError:
            continue
        ear = r[idx["ear"]].strip()
        mar = r[idx["mar"]].strip()
        diff = r[idx["mar_minus_ear"]].strip()
        crop = r[idx["crop_path"]].strip()
        if not crop:
            continue
        if not os.path.isabs(crop):
            crop = os.path.join(data_root, crop)
        geo = (
            float(ear) if ear else np.nan,
            float(mar) if mar else np.nan,
            float(diff) if diff else np.nan,
        )
        videos[vid].append((frame_idx, crop, geo))
        splits[vid] = r[idx["split"]].strip()
        subjects[vid] = int(r[idx["subject_id"]])

    # sanity: subject-disjoint splits
    subj_split = defaultdict(set)
    for vid, sp in splits.items():
        subj_split[subjects[vid]].add(sp)
    leaks = {s: v for s, v in subj_split.items() if len(v) > 1}
    if leaks:
        raise RuntimeError("Subject leak across splits: %s" % leaks)

    # forward-fill geometry inside each video
    windows = {"train": [], "val": [], "test": []}
    stats = {"videos": 0, "frames": 0, "geo_missing": 0, "excluded_mixed": 0}
    vids_sorted = sorted(videos.keys())
    if limit_videos:
        vids_sorted = vids_sorted[:limit_videos]
    cache_meta = None
    if cache_dir:
        with open(os.path.join(cache_dir, "meta.json"), "r") as f:
            cache_meta = json.load(f)
    for vid in vids_sorted:
        state = state_from_video_id(vid)
        if state is None:
            stats["excluded_mixed"] += 1
            continue
        frames = sorted(videos[vid])
        if cache_meta is not None:
            vmeta = cache_meta["videos"][vid]
            base = vmeta["base"]
            fidx = vmeta["frame_idx"]
            if [f[0] for f in frames] != fidx:
                raise RuntimeError("cache/manifest mismatch on %s" % vid)
            keys = [base + i for i in range(len(frames))]
        else:
            keys = None
        n = len(frames)
        if n == 0:
            continue
        geo = np.array([f[2] for f in frames], dtype=np.float32)  # [n,3]
        miss = int(np.isnan(geo).any(axis=1).sum())
        for c in range(geo.shape[1]):
            col = geo[:, c]
            bad = np.isnan(col)
            if bad.any():
                idxs = np.where(~bad)[0]
                if len(idxs) == 0:
                    col[:] = 0.0
                else:
                    col[bad] = np.interp(np.where(bad)[0], idxs, col[idxs])
        label = CLASSES.index(state)
        split = splits[vid]
        stride = stride_train if split == "train" else stride_eval
        paths = [f[1] for f in frames]
        for s in range(0, max(n - T + 1, 1), stride):
            e = s + T
            if e > n:
                e = n
                s = e - T
                if s < 0:
                    break
            win = {
                "geo": geo[s:e],
                "label": label,
                "video_id": vid,
                "subject": subjects[vid],
            }
            if keys is not None:
                win["rows"] = keys[s:e]
            else:
                win["paths"] = paths[s:e]
            windows[split].append(win)
        stats["videos"] += 1
        stats["frames"] += n
        stats["geo_missing"] += miss
    return windows, stats


class YawDDWindowDataset(Dataset):
    def __init__(self, window_list, img_size=128, train=False, video_map=None,
                 cache_dir=None):
        self.windows = window_list
        self.img_size = img_size
        self.train = train
        if video_map is None:
            vids = sorted({w["video_id"] for w in window_list})
            video_map = {v: i for i, v in enumerate(vids)}
        self.video_map = video_map
        self.cache_dir = cache_dir
        self._mm = None

    def _memmap(self):
        if self._mm is None:
            path = os.path.join(self.cache_dir, "frames_%d.npy" % self.img_size)
            n = 0
            with open(os.path.join(self.cache_dir, "meta.json"), "r") as f:
                meta = json.load(f)
            n = sum(len(v["frame_idx"]) for v in meta["videos"].values())
            self._mm = np.memmap(path, dtype=np.uint8, mode="r",
                                 shape=(n, self.img_size, self.img_size, 3))
        return self._mm

    def __len__(self):
        return len(self.windows)

    def get_labels(self):
        return [w["label"] for w in self.windows]

    def _load_frame(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.train and random.random() < 0.5:
            img = np.ascontiguousarray(img[:, ::-1])
        img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        img = img.astype(np.float32) / 255.0
        img = (img - IMG_MEAN) / IMG_STD
        return img.transpose(2, 0, 1)  # [3,H,W]

    def _load_frames(self, w):
        if "rows" in w:
            # rows within a window are consecutive -> single slice view
            rows = w["rows"]
            mm = self._memmap()
            arr = mm[rows[0]:rows[0] + len(rows)]  # [T,H,W,3] uint8 view
            assert arr.shape[0] == len(rows)
            if self.train and random.random() < 0.5:
                arr = arr[:, :, ::-1]  # uint8 view flip, no copy
            img = arr.astype(np.float32) / 255.0
            img = (img - IMG_MEAN) / IMG_STD
            img = img.transpose(0, 3, 1, 2)  # [T,3,H,W]
            return np.ascontiguousarray(img)
        return np.stack([self._load_frame(p) for p in w["paths"]])

    def __getitem__(self, i):
        w = self.windows[i]
        T = len(w.get("rows", w.get("paths", [])))
        frames = self._load_frames(w)
        geo = np.nan_to_num(w["geo"], nan=0.0).astype(np.float32)
        if geo.shape[0] != T:
            geo = geo[:T]
        return {
            "frames": torch.from_numpy(frames),
            "geo": torch.from_numpy(geo),
            "label": torch.tensor(w["label"], dtype=torch.long),
            "video_idx": torch.tensor(self.video_map[w["video_id"]], dtype=torch.long),
        }


def video_index_map(windows):
    vids = sorted({w["video_id"] for w in windows})
    return {v: i for i, v in enumerate(vids)}
