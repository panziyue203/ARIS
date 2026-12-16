# ARIS × GTF-Net: Gated Appearance–Geometry Fusion for Driver Fatigue Recognition

This repository contains the complete research artifact for:

**GTF-Net: Gated Appearance–Geometry Fusion with Causal Temporal Attention for Driver Fatigue Recognition**

The project was developed with the ARIS research workflow, trained on a dual
NVIDIA RTX 5090 workstation, and written using the CVPR 2026 author kit in
camera-ready format.

- **Paper PDF:** [`paper/main.pdf`](paper/main.pdf)
- **Paper source:** [`paper/main.tex`](paper/main.tex)
- **Training and evaluation code:** [`gtfnet/`](gtfnet/)
- **Complete run results:** [`results/`](results/)
- **Complete server results bundle (818 MB):** [GitHub Release `results-v1`](https://github.com/panziyue203/ARIS/releases/tag/results-v1)
- **Figure and table generation scripts:** [`analysis/`](analysis/)

## Repository layout

| Path | Description |
|---|---|
| `paper/` | CVPR 2026 LaTeX source, vector figures, tables, bibliography, and compiled 12-page PDF |
| `gtfnet/src/` | GTF-Net, all baseline models, dataset pipeline, training engine, gate analysis, and efficiency benchmark |
| `gtfnet/scripts/` | Two-GPU experiment scripts for the main comparison and ablations |
| `results/` | Compact flat metrics, per-epoch histories, confusion matrices, gate analysis, and efficiency measurements; complete per-run directories with predictions and checkpoints are in the `results-v1` Release |
| `analysis/` | Scripts that regenerate the architecture figure, plots, tables, and summary JSON from `results/` |
| `idea-stage/` and `refine-logs/` | ARIS research proposal, experiment plan, and refinement documents |
| `cvpr_template/` | Official CVPR 2026 LaTeX author-kit snapshot |
| `aris_repo/` | Archived snapshot of the upstream ARIS framework used during the project |
| `.trae/` | ARIS workflow skill configuration used for the automated research process |
| `NARRATIVE_REPORT.md` and `CLAUDE.md` | Research narrative and environment notes |

## Method summary

GTF-Net classifies each causal 30-frame face-video window into **Normal**,
**Talking**, or **Yawning**:

1. A shared-weight ImageNet-initialized ResNet-18 encodes each face crop.
2. A compact causal dilated TCN encodes per-frame EAR/MAR geometry.
3. A per-timestep sigmoid gate blends the 128-d appearance and geometric embeddings.
4. A two-layer causally masked transformer aggregates the fused history.
5. Learned-query attention pooling and an MLP produce the class distribution.

All temporal modules are causal: a prediction at time `t` only uses frames
with index at most `t`.

## Dataset and protocol

- Public dataset: **YawDD**
- 47 subjects partitioned into person-disjoint 33/5/9 train/val/test subjects
- 320 usable videos before excluding 13 ambiguous `Talking&Yawning` videos
- 307 videos used for the three-class protocol: 105 Normal, 100 Talking, 102 Yawning
- 1-second windows (`T = 30` frames at 30 fps)
- Train/evaluation strides: 15 and 30
- 9,655 train, 715 validation, and 1,408 test windows
- 3 random seeds for GTF-Net and 2 seeds for each baseline
- 22 total runs: 15 main/baseline runs plus 7 ablation runs

The raw YawDD videos and the face-crop cache are not included because of dataset
size and licensing. The code expects a subject-disjoint manifest with face-crop
paths and per-frame EAR/MAR values; see `gtfnet/src/data.py` for the required
columns.

## Headline results

Person-disjoint YawDD test split; window-level results are percentages reported
as mean ± standard deviation over seeds.

| Method | Accuracy | Macro-F1 | Video accuracy |
|---|---:|---:|---:|
| Frame-CNN (B1) | 71.6 ± 0.3 | 68.9 ± 0.3 | 77.1 ± 1.2 |
| Mean-Pool (B2) | 73.7 ± 0.9 | 70.0 ± 1.9 | 70.3 ± 8.4 |
| CNN+LSTM (B3) | 76.3 ± 1.5 | 74.0 ± 1.7 | 78.0 ± 2.4 |
| CNN+TCN (B4) | **76.5 ± 1.8** | 73.9 ± 1.5 | **83.1 ± 4.8** |
| Geo-TCN (B5) | 72.9 ± 2.0 | 67.3 ± 1.4 | 72.0 ± 3.6 |
| App-Attn (B6) | 73.6 ± 1.0 | 71.5 ± 1.9 | 82.2 ± 1.2 |
| **GTF-Net (ours)** | 76.3 ± 0.8 | 73.5 ± 0.5 | 80.8 ± 2.0 |

GTF-Net has the smallest macro-F1 seed variance and improves over its own
single-stream variants by 2.0–6.2 macro-F1 points. On one RTX 5090, its
single-window forward pass takes 1.7 ms (17,570 frames per second).

## Reproducing the results

All commands assume the repository root unless noted otherwise.

```bash
# 1. Prepare a face-crop cache from the YawDD manifest
python3 gtfnet/src/build_cache.py /path/to/frame_cache

# 2. Run the full training/evaluation matrix on two GPUs
bash gtfnet/scripts/gpu0.sh &
bash gtfnet/scripts/gpu1.sh

# 3. Regenerate tables, figures, and paper summaries
python3 analysis/make_tables.py
python3 analysis/make_figures.py
python3 analysis/make_architecture.py

# 4. Rebuild the CVPR 2026 camera-ready paper
cd paper
latexmk -pdf main.tex
```

The compact `results/*.json` and `results/*_history.jsonl` files are sufficient
to regenerate all paper tables and plots. To rerun gate analysis or inspect the
raw server artifacts, download
[`gtfnet-server-results.tar.gz`](https://github.com/panziyue203/ARIS/releases/download/results-v1/gtfnet-server-results.tar.gz)
and extract it from the repository root:

```bash
tar -xzf gtfnet-server-results.tar.gz
```

This restores the 22 complete per-run directories—including `metrics.json`,
`history.jsonl`, `test_predictions.csv`, and `best.pt`—together with the
training logs. The gate-behavior analysis can then be produced with:

```bash
python3 gtfnet/src/analyze_gates.py \
  results/gtfnet_s0/best.pt results/gate_analysis.json
```

## Reporting notes

- The paper reports multi-seed mean ± standard deviation; single-seed ablations
  are shown without `±`.
- The gate analysis uses the first 80 ground-truth Yawning windows from the test
  split, not a filtered set of model predictions.
- The paper intentionally omits an MACs comparison because the archived
  `count_flops` implementation does not count batch and 1-D convolution
  dimensions correctly. Parameter counts, latency, and FPS are retained.
- All main-table numbers are generated from `results/*.json`; they are not
  manually copied.
- The complete server bundle has SHA-256
  `950a319b763e53e4a3511ddc61d0072bfb260c8ef623b6f16a26abd43dd2716a`.

## License

The GTF-Net code and research artifacts are released under the MIT License.
The included ARIS framework snapshot retains its license in
`aris_repo/LICENSE`; the CVPR template files retain the terms of the official
CVPR author kit.
