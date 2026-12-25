# Figures — provenance and status
| File | Content | Data status | Caveat to repeat in the caption |
|---|---|---|---|
| fig1_data_funnel | row counts per stage | VERIFIED as recorded (executed-notebook outputs) | final staging run; Pass-1 is 23.7% of survivors |
| fig2_teacher_mix | logged teacher calls and cost | VERIFIED as recorded | excludes the Colab vLLM run |
| fig3_linear_vs_xlmr | frozen-embedding LR vs XLM-R | VERIFIED as recorded | single seed, silver, lineage B |
| fig4_metric_lineage_conflict | README/registry vs commit-message metrics | HISTORICAL UNVERIFIED vs commit message | shows an unresolved conflict; **do not use as a result figure** |
| fig5_ner_per_class_historical | NER per-class F1 vs support | HISTORICAL UNVERIFIED | exact-span, silver/weak labels, row-level split |
All values are transcribed in `_build/build_figures.py`; regenerate with `python research_reports/preprint_v0.2/_build/build_figures.py`. No figure uses recomputed data. PDF/SVG/PNG provided for each.
