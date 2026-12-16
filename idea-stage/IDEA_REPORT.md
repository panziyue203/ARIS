# IDEA_REPORT — Driver Fatigue Recognition (ARIS Idea-Discovery Stage)

Date: 2026-12-16 · Executor: Trae + ARIS skills · Data host: 10.29.179.101:6422 (pzy)

## 1. Research Direction

Vision-based driver fatigue recognition (yawning / drowsy-eye behaviors) from in-cabin face video, with **person-disjoint** evaluation and **causal (real-time) prediction** constraints.

## 2. Gap Analysis (from literature and local prior work)

1. **Frame-level appearance bias.** Most CNN pipelines classify single face frames; yawning is an inherently *temporal* event (mouth opening phase → apex → recovery). Single-frame models confuse talking with yawning at apex frames.
2. **Handcrafted-only pipelines plateau.** EAR/MAR geometric pipelines are robust to appearance (glasses, lighting) but cannot distinguish talking from yawning reliably without calibrated per-person baselines.
3. **Non-causal temporal models.** Published YawDD pipelines aggregate with BiLSTM / whole-video pooling — uses future frames, not deployable for real-time alerting.
4. **No fair two-stream comparison.** Appearance vs. geometry streams are usually evaluated under different splits/protocols, so their complementarity is asserted, not measured under one protocol.

## 3. Ranked Ideas

| Rank | Idea | Risk | Expected gain |
|---|---|---|---|
| 1 | **GTF-Net**: Gated Two-Stream Fusion Network — shared CNN appearance stream + causal TCN geometric stream (EAR/MAR), per-timestep sigmoid gating, causal transformer temporal aggregation | low (all components runnable on existing caches) | macro-F1 over both single-stream baselines; real-time claim |
| 2 | Calibration-free per-person baseline normalization via contrastive anchoring | high (needs reference videos) | uncertain |
| 3 | Frequency-domain (yawn rhythm) analysis on EAR/MAR | medium | marginal |

**Selected: Idea 1.** Novelty positioning: not "yet another backbone", but a *measured* fusion study under a single person-disjoint, causal, window-level protocol with matched-capacity baselines — filling gap 4 while being deployable (gap 3).

## 4. Success Criteria

- Full model (GTF-Net) > appearance-only and geometry-only variants on test macro-F1 (person-disjoint).
- All baselines trained under identical windows, splits, augmentation, and budget.
- Gating behavior visualized (gate open toward geometry during yawn apex).
- Complete, reproducible run matrix on the remote GPU server (2×RTX 5090).
