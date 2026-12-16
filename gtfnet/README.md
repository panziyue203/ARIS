# GTF-Net: Gated Two-Stream Fusion for Causal Driver Fatigue Recognition

Official code for the paper *"GTF-Net: Gated Appearance–Geometry Fusion with Causal Temporal Attention for Driver Fatigue Recognition"*.

## Overview

GTF-Net recognizes driver fatigue states (**Normal / Talking / Yawning**) from a causal window of T face-crop frames:

- **Appearance stream**: shared-weight ResNet-18 per frame.
- **Geometric stream**: causal TCN over per-frame EAR/MAR features from a facial-landmark front-end.
- **Gated fusion**: per-timestep sigmoid gate blends the two streams.
- **Causal temporal attention**: transformer aggregation with a causal mask — prediction at time t never reads frames after t (real-time safe).

All models are evaluated under one **person-disjoint** protocol on the public YawDD dataset (train 33 / val 5 / test 9 subjects), window-level and video-level metrics.

## Repository layout

```
gtfnet/src/
  data.py    # window dataset from YawDD seq30 face-crop cache (no pandas needed)
  models.py  # GTF-Net + all baselines (frame CNN, mean-pool, LSTM, TCN, geo-only, ...)
  engine.py  # training loop, metrics, early stopping, latency benchmark
  main.py    # CLI entry
gtfnet/scripts/
  gpu0.sh    # main model + ablation run matrix
  gpu1.sh    # baseline run matrix
```

## Environment

- Python 3.10, PyTorch >= 2.x (CUDA), torchvision, OpenCV, NumPy. No other dependencies.

## Data preparation

1. Obtain the public **YawDD** dataset (yawning videos, 320 AVI files, 47 subjects).
2. Extract face crops for all frames resampled to 30 fps (any facial landmark front-end; we use a MediaPipe face-mesh based extractor that also writes EAR/MAR per frame).
3. Produce a manifest CSV with columns
   `split,subject_id,label_name,label_id,video_id,source_video_id,frame_idx,path,crop_path,feature_path,ear,mar,mar_minus_ear`
   where `crop_path` points to the face-crop JPEG of `frame_idx`.
   Splits must be **subject-disjoint** (the split used in the paper: 33/5/9 subjects).

The class label is derived from the official video-level state suffix of `video_id` (`Normal` / `Talking` / `Yawning`), not from the manifest label columns.

## Training

```bash
python3 gtfnet/src/main.py --model gtfnet --seed 0 --T 30 --out results/gtfnet_s0 \
  --data-root /path/to/yawdd_workspace
```

Key arguments: `--model {gtfnet, gtfnet_concat, gtfnet_sum, gtfnet_bi, app_attn, geo_tcn, frame_cnn, mean_pool, cnn_lstm, cnn_tcn}`, `--geo-slice {full, ear, earmar}`, `--T`, `--seed`, `--smoke` (fast sanity run).

Full experiment matrix: `bash gtfnet/scripts/gpu0.sh` and `bash gtfnet/scripts/gpu1.sh` (one per GPU).

Each run writes `results/<run>/metrics.json` (test metrics + confusion matrix + video-level vote), `history.jsonl` (per-epoch curve), `test_predictions.csv`.

## Results

Person-disjoint test split of YawDD (9 test subjects, 1,408 windows, 64 videos);
window-level accuracy / macro-F1 in %, mean±std over seeds (3 for GTF-Net, 2 for
baselines). Reproduced by `python analysis/make_tables.py` from `results/`.

| Method | Acc | Macro-F1 | Video Acc |
|---|---|---|---|
| Frame-CNN | 71.6±0.3 | 68.9±0.3 | 77.1±1.2 |
| Mean-Pool | 73.7±0.9 | 70.0±1.9 | 70.3±8.4 |
| CNN+LSTM | 76.3±1.5 | 74.0±1.7 | 78.0±2.4 |
| CNN+TCN | 76.5±1.8 | 73.9±1.5 | 83.1±4.8 |
| Geo-TCN | 72.9±2.0 | 67.3±1.4 | 72.0±3.6 |
| App-Attn (ours w/o geometry) | 73.6±1.0 | 71.5±1.9 | 82.2±1.2 |
| **GTF-Net (ours)** | **76.3±0.8** | **73.5±0.5** | 80.8±2.0 |

Ablations (see paper): concatenation fusion trails the full model; summation fusion
matches the gate on accuracy (streams are complementary after projection) while the
gate additionally exposes interpretable per-timestep weights; the bidirectional
(non-causal) variant does not improve; T=15 windows lose 5.7 macro-F1; EAR-only
geometry loses 2.8 macro-F1. GTF-Net processes a 30-frame window in 1.7 ms on one
RTX 5090 (~17.6k FPS, two orders of magnitude faster than real time).

## Citation

```bibtex
@inproceedings{gtfnet2026,
  title={GTF-Net: Gated Appearance--Geometry Fusion with Causal Temporal Attention for Driver Fatigue Recognition},
  author={Pan, Ziyue},
  booktitle={Proc. CVPR},
  year={2026}
}
```

## License

MIT.
