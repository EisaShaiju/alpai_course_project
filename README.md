# Selective Knowledge Distillation for Machine Unlearning on Facial-Recognition Networks

**AI60202 — Advanced Learning Paradigms for AI · Term Project, Group 1**
Love Mehrotra (23PH10027) · Eisa Shaiju (23MI3PE05) · Anuj Asthana (23EE10009)

Compress a ResNet-50 face recogniser into a MobileNetV2 student **and** make it forget five specific
identities — in a single distillation pass, without the student ever seeing those identities' labels.

## Headline result

| Model | Params | Retain top-1 | Forget-train top-1 | KL to oracle |
|---|---|---|---|---|
| Expert ResNet-50 | 24.5M | 37.88% | **53.77%** | 0.559 |
| Shadow oracle (retrained without the forget ids) | 24.5M | 41.45% | 0.00% | 0 |
| MobileNetV2 — plain KD | 2.9M | 13.23% | **13.21%** | 0.630 |
| **MobileNetV2 — selective KD (ours)** | **2.9M** | **13.43%** | **0.00%** | **0.591** |

Compression alone is *not* unlearning: the plain-KD student inherits the Expert's memorisation.
Selective KD drives it to exactly 0% at no cost in retain accuracy, 8.57× smaller and 3.25× faster on
CPU. A deployed model can be made to forget post-hoc in **20 seconds** of GPU time.

Full write-up, including the privacy evaluation and ablations:
[`ALPAI_Group1_Selective_KD_Unlearning.pdf`](ALPAI_Group1_Selective_KD_Unlearning.pdf).

## Repository

| Path | What it is |
|---|---|
| `03_final_full_pipeline.ipynb` | **The project.** Self-contained: leak-free split, Expert, Shadow oracle, both students, ablations, post-hoc unlearning, privacy attacks, efficiency, figures, report pack. |
| `02_shadow_selective_unlearning.ipynb` | Earlier notebook covering the main pipeline only. Superseded by `03`. |
| `01_expert_kd_leakfree.ipynb` | Leak-free split + Expert audit + a ResNet-18 student. Historical. |
| `paper/main.tex`, `paper/refs.bib` | LaTeX source of the report. `pdflatex` → `bibtex` → `pdflatex` ×2. |
| `paper/fig1-5.pdf` | Figures, copied from `report/figs/`. |
| `report/figs.py` | Regenerates the figures from `report/results.json`. |
| `report/results.json` | Every measured number quoted in the report. |
| `report/make_report.py` | Earlier ReportLab draft of the report. Superseded by `paper/`. |
| `ALPAI_Group1_Selective_KD_Unlearning.pdf` | Submitted report (same file as `paper/main.pdf`). |

## Reproducing

On Kaggle with **GPU T4 ×2** and internet on, attach two datasets — one providing
`img_align_celeba/` and one providing `identity_CelebA.txt` — then run
`03_final_full_pipeline.ipynb` top to bottom.

Everything is configured in section 2:

- `FAST_RUN = True` (default) — reduced epoch budget, every stage runs, ~1–3 h.
  Set `False` for the full ~4.5 h run.
- `STAGE` — toggles ablations, post-hoc, privacy, robustness and extensions independently.
- `RESUME = True` — reuses any checkpoint already in `/kaggle/working`, so an interrupted run
  continues instead of restarting.

Each stage appends to `report_pack.json` as it finishes, so a session that dies still leaves every
completed stage on disk. Outputs: `report_pack.json`, `report_tables.md`, `figs.zip`.

Then locally, to rebuild the report from those results:

```
cd report && python figs.py                     # writes figs/*.pdf
cp figs/main.pdf     ../paper/fig1.pdf
cp figs/curves.pdf   ../paper/fig2.pdf
cp figs/ablations.pdf ../paper/fig3.pdf
cp figs/posthoc.pdf  ../paper/fig4.pdf
cp figs/privacy.pdf  ../paper/fig5.pdf
cd ../paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

## Method, in one block

Retain images copy the Expert with the forget-class logits masked, plus their true label. Forget
images copy the Shadow oracle and get **no** label term:

```
y_i ∈ R :  α·T²·KL( σ(z̃_t/T) ‖ σ(z_s/T) ) + (1−α)·CE(z_s, y_i)
y_i ∈ F :      T²·KL( σ(z_sh/T) ‖ σ(z_s/T) )
```

with `T = 4`, `α = 0.7`, and `z̃_t,j = −10⁴` for `j ∈ F` — which is exactly conditioning the teacher
on non-membership of the forget set. The loss ships with unit tests asserting it reduces to standard
Hinton KD when the forget set is empty, ignores the Expert entirely on forget images, and is zero when
the student matches its target.

## Note on the reported numbers

Hardware was data-loading-bound (~159 s/epoch) and the deadline allowed ~3 h of compute, so all models
were trained for 5 epochs (ablations 1). **Nothing is trained to convergence** and absolute accuracies
are well below this pipeline's potential — the Expert reached 60.4% test top-1 at 12 epochs in the
mid-term review. All comparisons are budget-matched, so the relative conclusions hold. See §4 and §7
of the report.

## AI usage

Anthropic Claude (via Claude Code) was used to write and debug the codebase and to help draft the
report from measured output. All experimental design decisions and success thresholds were set by the
authors before results were seen; every number is a measured output of this code. See §9 of the report.
