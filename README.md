# ARIS × GTF-Net: Gated Appearance–Geometry Fusion for Driver Fatigue Recognition

Research artifacts produced end-to-end with the **ARIS** workflow
([Auto-claude-code-research-in-sleep](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep))
on a remote dual-RTX-5090 server: idea discovery → experiment plan → 22 training
runs → honest analysis → CVPR 2026-format paper.

**Paper**: *GTF-Net: Gated Appearance–Geometry Fusion with Causal Temporal
Attention for Driver Fatigue Recognition* — `paper/main.pdf`
(8 pages of main text + references, CVPR 2026 author kit, review mode).

## Contents

| Path | What it is |
|---|---|
| `paper/` | CVPR 2026 LaTeX source, figures, auto-generated tables, compiled PDF |
| `src/` + `scripts/` | GTF-Net training code and the full run matrix (PyTorch, no extra deps) |
| `analysis/` | Scripts that regenerate every table and figure directly from `results/` JSONs |
| `results/` | Per-run metrics, per-epoch logs, test predictions, gate analysis, efficiency benchmark |
| `idea-stage/`, `refine-logs/`, `NARRATIVE_REPORT.md`, `CLAUDE.md` | ARIS research-workflow documents (idea report, final proposal, experiment plan) |

## Headline results (person-disjoint YawDD, 9 test subjects)

| Method | Acc | Macro-F1 | Video Acc |
|---|---|---|---|
| Frame-CNN | 71.6 | 68.9 | 77.1 |
| CNN+LSTM | 76.3 | 74.0 | 78.0 |
| CNN+TCN | 76.5 | 73.9 | 83.1 |
| Geo-TCN (geometry only) | 72.9 | 67.3 | 72.0 |
| App-Attn (appearance only) | 73.6 | 71.5 | 82.2 |
| **GTF-Net (ours)** | **76.3±0.8** | **73.5±0.5** | 80.8±2.0 |

GTF-Net runs a 30-frame causal window in **1.7 ms** on one RTX 5090
(~17.6k FPS). All numbers are mean±std over seeds, produced by
`analysis/make_tables.py` from the raw run JSONs — nothing is hand-copied.

## Reproduce

```bash
# data: public YawDD + face crops/EAR-MAR manifest (see src/data.py docstring)
python3 src/build_cache.py /path/to/frame_cache      # one-time decode cache
bash scripts/gpu0.sh & bash scripts/gpu1.sh          # 22-run matrix, 2 GPUs, ~3 h
python3 src/analyze_gates.py results/gtfnet_s0/best.pt results/gate_analysis.json
python3 src/bench_efficiency.py results/efficiency.json
python analysis/make_tables.py && python analysis/make_figures.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## License

MIT.
