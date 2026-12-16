# NARRATIVE_REPORT — GTF-Net (input to paper-writing stage)

## One-sentence story
Driver fatigue recognition needs both appearance and geometric evidence, and needs it
causally for real-time alerting; GTF-Net shows that a per-timestep gate over a
ResNet-18 appearance stream and a causal EAR/MAR TCN stream, aggregated by causally
masked attention, beats matched-capacity baselines under a person-disjoint YawDD
protocol while running in real time.

## Why the problem matters
Fatigue-related crashes are a leading accident cause; camera-based monitoring is the
only contact-free, mass-deployable modality. Prior pipelines are either accurate but
non-causal (bidirectional / whole-video aggregation) or causal but single-stream.

## What we did (method, plainly)
- Causal windows of 30 face crops (1 s @ 30 fps) + per-frame [EAR, MAR, EAR-MAR].
- Appearance: shared-weight ImageNet-initialized ResNet-18 per frame -> 128-d.
- Geometry: 3-d features -> causal dilated TCN (dilations 1/2/4, width 64) -> 128-d.
- Per-timestep sigmoid gate blends the two 128-d embeddings.
- 2-layer causally-masked transformer (4 heads) + learned-query attention pooling.
- Head: MLP -> 3 classes (Normal / Talking / Yawning).

## Experimental setup (all numbers real, from results/)
- YawDD public, 307 videos (13 Talking&Yawning mixed-state videos excluded),
  47 subjects split 33/5/9 (person-disjoint), 9655/715/1408 windows (T=30).
- Class-weighted CE + label smoothing 0.05, AdamW 1e-4, cosine, 18-epoch budget,
  early stop on val macro-F1 (patience 5), batch 24, bf16, flip augmentation.
- Metrics: window Acc / macro-F1, video-level vote Acc, params/MACs/latency.
- Seeds: 3 for GTF-Net, 2 for baselines; ablations seed 0.

## Findings (fill with final numbers from results/summary.json)
1. Temporal > single-frame: (B1 vs all baselines)
2. Fusion > each single stream: (B5, B6 vs GTF-Net)
3. Gate > static fusion: (concat / sum ablations)
4. Causality is nearly free: (bi-directional ablation)
5. T=30 > T=15; geometry channels matter (EAR-only ablation)
6. Real-time: latency table.

## Limitations to state honestly
- Video-level labels inherited by windows; no event-level annotation.
- Single dataset; YawDD is staged (in-cabin, cooperative subjects).
- Landmark front-end quality bounds the geometric stream.

## Figures/tables plan
- Fig 1 architecture (analysis/make_architecture.py)
- Fig 2 confusion B1 vs GTF-Net (analysis/make_figures.py)
- Fig 3 gate over yawn windows + EAR/MAR (results/gate_analysis.json)
- Fig 4 training curves (results/gtfnet_s0_history.jsonl)
- Tab 1 main comparison, Tab 2 ablations, Tab 3 efficiency
  (analysis/make_tables.py from results/*.json)
