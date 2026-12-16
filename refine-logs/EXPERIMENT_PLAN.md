# EXPERIMENT_PLAN — ARIS Experiment Bridge

Compute: remote 10.29.179.101 (2×RTX 5090 32GB, torch 2.11+cu128, /usr/bin/python3, no pip/pandas → numpy/torch/PIL/cv2 only). Data: ~/fatigue_distraction_fusion/{manifests,cache/yawndd_face_crops_seq30}.

## E0 Smoke (5 min)
Build windows from manifest, dataloader iteration, one forward/backward per model variant on 1% subset, one full epoch on 2 videos. Gate: no NaN, loss decreases.

## E1 Main comparison (Table 1) — GTF-Net 3 seeds, all baselines 2 seeds (mean±std)
| ID | Model | Temporal | Streams |
|----|-------|----------|---------|
| B1 | ResNet-18 center frame | none | appearance |
| B2 | ResNet-18 + mean pool | orderless | appearance |
| B3 | ResNet-18 + LSTM | causal | appearance |
| B4 | ResNet-18 + TCN | causal | appearance |
| B5 | Geo-TCN | causal | geometry |
| B6 | ResNet-18 + causal attention (ours w/o geo) | causal | appearance |
| O  | GTF-Net (gated fusion + causal attention) | causal | both |

Budget: 20 epochs, bf16 AMP, batch 24, lr 1e-4 cosine, weighted CE. Early stop on val macro-F1 (patience 6). Test once.

## E2 Ablations (Table 3) — 1 seed (seed 0)
- A1 fusion=concat, A2 fusion=sum
- A4 bidirectional (non-causal) attention
- A5 T=15 (with T=30 main result serving as the mid point)
- A7 geometry=EAR only (vs full EAR+MAR+diff)

## Protocol amendment (found at data ingestion)
13 videos carry the ambiguous official label "Talking&Yawning"; the 3-class
protocol excludes them (307 videos used: Normal 105 / Talking 100 / Yawning 102),
disclosed in the paper. Excluded videos never enter train/val/test.

## Time budget (user-approved ≤3-4h wall)
20 runs total, 10 per GPU sequential. Estimated 10-18 min/run → ~2.5h per GPU.

## Run matrix on 2 GPUs
GPU0: gtfnet×3 + app_attn×2 + 5 ablations. GPU1: 5 baselines × 2 seeds.
`nohup` + per-run logs; results JSON per run in results/.

## Acceptance
- All runs produce metrics.json + test predictions; no NaN; val/test subject disjointness asserted at runtime.
- Report mean±std over seeds for main table; single-seed for ablations (stated in paper).
- If ImageNet pretrained weights are not downloadable on the server, all models train from scratch under identical budget (disclosed in paper).
