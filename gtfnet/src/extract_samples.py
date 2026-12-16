"""Extract example face crops (Normal / Talking / Yawning) for the paper.

Copies a few representative JPEGs from the server-side cache into a small
zip that can be downloaded and assembled into a qualitative figure locally.
"""
import os
import shutil
import sys
import zipfile

DATA_ROOT = "/home/pzy/fatigue_distraction_fusion"
OUT = sys.argv[1] if len(sys.argv) > 1 else "results/sample_frames.zip"
STATE_DIR = {"Normal": [], "Talking": [], "Yawning": []}

CACHE = os.path.join(DATA_ROOT, "cache", "yawndd_face_crops_seq30")


def main():
    videos = sorted(os.listdir(CACHE))
    picked = {"Normal": None, "Talking": None, "Yawning": None}
    for v in videos:
        state = v.split("-")[-1]
        if state not in picked or picked[state] is not None:
            continue
        if "glasses" in v.lower() or "Sun" in v:  # prefer plain-view subjects
            continue
        d = os.path.join(CACHE, v)
        frames = sorted(os.listdir(d))
        if len(frames) > 100:
            picked[state] = (d, frames)
    with zipfile.ZipFile(OUT, "w") as z:
        for state, item in picked.items():
            if item is None:
                continue
            d, frames = item
            for fi in [20, 45, 70]:
                src = os.path.join(d, frames[fi])
                arc = "%s_%02d.jpg" % (state, fi)
                z.write(src, arc)
    print("wrote", OUT, "from", {k: v[0] if v else None for k, v in picked.items()})


if __name__ == "__main__":
    main()
