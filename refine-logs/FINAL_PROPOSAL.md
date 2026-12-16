# FINAL_PROPOSAL — GTF-Net: Gated Two-Stream Fusion for Causal Driver Fatigue Recognition

## Method

Input: a causal window of T=30 consecutive face-crop frames (1 s @ 30 fps) + per-frame geometric features g_t = [EAR_t, MAR_t, MAR_t−EAR_t] from a facial-landmark front-end (precomputed).

1. **Appearance stream**: shared-weight ResNet-18 encoder per frame → 512-d, projected to d=128.
2. **Geometric stream**: causal TCN (hidden 64, dilations 1/2/4) over {g_t} → projected to d=128.
3. **Temporal aggregation**: 2-layer transformer encoder with *causal mask* over the T frame embeddings of the fused (or single) stream.
4. **Gated fusion** (per timestep): z_t = σ(W_f [a_t; m_t] + b), h_t = z_t ⊙ a_t + (1−z_t) ⊙ m_t.
5. **Head**: attention pooling (learned query) → MLP → 3-way softmax {Normal, Talking, Yawning}.

Loss: class-weighted cross-entropy. All modules strictly causal: prediction at time t never reads frames > t.

## Claims (evidence-bound)

- C1: Temporal window models beat single-frame models on person-disjoint YawDD (table 1).
- C2: Gated two-stream fusion beats each single stream and beats static fusion (concat/sum) (tables 1, 3).
- C3: Causality costs little vs. non-causal aggregation while enabling real-time use (ablation table 3).
- C4: The method runs in real time on one consumer GPU (efficiency table).

## Protocol

- Dataset: public YawDD (320 videos, 47 subjects, 3 official video-level labels).
- Person-disjoint split: train 33 subjects / 225 videos, val 5 / 31, test 9 / 64 (reuse verified split in existing manifests; disjointness re-verified in code).
- Windows: T=30, stride 15 (train), stride 30 (val/test), no cross-video windows.
- Metrics: window-level accuracy / macro-F1, per-class recall, video-level majority-vote accuracy; params / GFLOPs / latency.
- Seeds: 3 seeds for the main table; mean±std reported.
