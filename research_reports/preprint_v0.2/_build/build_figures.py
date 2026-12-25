"""Figures from values recorded in committed artefacts. Status of each figure in caption + FIGURES_README.md."""
import pathlib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = pathlib.Path(__file__).resolve().parents[1] / "figures"; OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"blue": "#2b6cb0", "orange": "#dd6b20", "grey": "#718096", "green": "#2f855a", "red": "#c53030"}
def save(fig, name):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight")
    plt.close(fig)

# F1 funnel (VERIFIED as recorded: executed-notebook outputs)
stages = [("Canonical", 713239), ("Cleaned", 685214), ("Prefiltered", 46110), ("Pass-1\nclassified", 10938),
          ("Target-event\narticles", 7210), ("Pass-2\nevents", 9197), ("Verified\nevents", 8935), ("Incidents", 8351)]
fig, ax = plt.subplots(figsize=(7.2, 3.2))
bars = ax.bar(range(len(stages)), [v for _, v in stages], color=C["blue"])
ax.set_yscale("log"); ax.set_xticks(range(len(stages))); ax.set_xticklabels([s for s, _ in stages], fontsize=7.5)
for b, (_, v) in zip(bars, stages): ax.text(b.get_x() + b.get_width() / 2, v * 1.12, f"{v:,}", ha="center", fontsize=7.5)
ax.set_ylabel("rows (log scale)"); ax.set_ylim(1e3, 2e6)
ax.set_title("Data funnel of the final staging run (executed-notebook outputs)", fontsize=9)
fig.text(0.01, -0.04, "Source: notebooks/staging 02, 02b, 03, 04, 08, 11, 12. Note: Pass-1 covers 23.7% of the 46,110 prefilter survivors; "
         "prefilter recall vs teacher labels = 89.4%.", fontsize=6.5, color=C["grey"])
save(fig, "fig1_data_funnel")

# F2 teacher call mix (VERIFIED as recorded: 99 dashboard)
labels = ["ollama qwen2.5:7b", "openrouter llama-3.3-70b", "ollama llama-3.1-8b", "openrouter llama-3.1-8b", "groq 70b", "other (3)"]
calls = [11840, 992, 200, 100, 9, 9]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
ax.barh(labels[::-1], calls[::-1], color=C["orange"]); ax.set_xscale("log"); ax.set_xlabel("logged calls (log scale)")
for i, v in enumerate(calls[::-1]): ax.text(v * 1.1, i, f"{v:,}", va="center", fontsize=7.5)
ax.set_xlim(1, 4e4)
ax.set_title("Teacher calls by provider/model (cost: $0.3596 + $0.0045 = $0.364)", fontsize=9)
fig.text(0.01, -0.06, "Source: 99_cost_quality_dashboard output. A Colab vLLM run (Qwen2.5-14B-AWQ, A100) is not in this table; call count MISSING.",
         fontsize=6.5, color=C["grey"])
save(fig, "fig2_teacher_mix")

# F3 frozen linear head vs fine-tuned XLM-R (VERIFIED as recorded, single seed, lineage B)
tasks = ["Relevance\n(macro-F1)", "Event type\n(micro-F1)", "Evidence\n(macro-F1)"]
lin, xlmr = [0.799, 0.862, 0.729], [0.909, 0.962, 0.793]
fig, ax = plt.subplots(figsize=(5.2, 3.0)); x = range(3); w = 0.36
ax.bar([i - w / 2 for i in x], lin, w, label="MiniLM embeddings + LR", color=C["grey"])
ax.bar([i + w / 2 for i in x], xlmr, w, label="XLM-R base fine-tune", color=C["blue"])
for i in x:
    ax.text(i - w / 2, lin[i] + .008, f"{lin[i]:.3f}", ha="center", fontsize=7.5)
    ax.text(i + w / 2, xlmr[i] + .008, f"{xlmr[i]:.3f}", ha="center", fontsize=7.5)
ax.set_xticks(list(x)); ax.set_xticklabels(tasks); ax.set_ylim(0.6, 1.02); ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.set_title("Silver-test agreement, same split (lineage B, single seed)", fontsize=9)
fig.text(0.01, -0.06, "Source: colab_build_classifiers output. Silver labels, 20% held-out, no CI. Not comparable with lineage-A numbers.", fontsize=6.5, color=C["grey"])
save(fig, "fig3_linear_vs_xlmr")

# F4 lineage discrepancy (HISTORICAL_UNVERIFIED / commit-message values): documented, not reconciled
fig, ax = plt.subplots(figsize=(6.2, 3.0))
rows = [("Relevance F1", 0.917, 0.9074), ("Event type macro-F1", 0.884, 0.9587), ("Evidence F1 (blended / INT8)", 0.687, 0.6868)]
x = range(len(rows)); w = 0.36
ax.bar([i - w / 2 for i in x], [r[1] for r in rows], w, label="README / registry (lineage A, FP32, documented)", color=C["blue"])
ax.bar([i + w / 2 for i in x], [r[2] for r in rows], w, label="Commit a34edb4 (INT8 rescoring, reconstructed split)", color=C["orange"])
for i, r in enumerate(rows):
    ax.text(i - w / 2, r[1] + .008, f"{r[1]:.3f}", ha="center", fontsize=7.5); ax.text(i + w / 2, r[2] + .008, f"{r[2]:.4f}", ha="center", fontsize=7.5)
ax.set_xticks(list(x)); ax.set_xticklabels([r[0] for r in rows], fontsize=8); ax.set_ylim(0.5, 1.05); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
ax.set_title("Same model names, two recorded results: UNRECONCILED", fontsize=9, color=C["red"])
fig.text(0.01, -0.30, "Different splits, thresholds (0.0982 vs 0.81) and possibly different checkpoints; rescoring thresholds were chosen on the reported rows.", fontsize=6.5, color=C["grey"])
save(fig, "fig4_metric_lineage_conflict")

# F5 NER per-class F1 vs support (HISTORICAL_UNVERIFIED, docs)
ner = {"DISASTER_TYPE": (0.970, 249), "CROP": (0.935, 32), "VEHICLE": (0.930, 527), "CRIME_TYPE": (0.923, 298), "PERSON": (0.907, 2284),
       "LOCATION": (0.821, 2759), "ORG": (0.773, 2302), "NUMBER": (0.743, 131), "DATE": (0.555, 105), "QUANTITY": (0.0, 1)}
fig, ax = plt.subplots(figsize=(6.2, 3.1))
ax.scatter([v[1] for v in ner.values()], [v[0] for v in ner.values()], color=C["blue"])
for k, (f, n) in ner.items(): ax.annotate(k, (n, f), xytext=(4, 3), textcoords="offset points", fontsize=7)
ax.set_xscale("log"); ax.set_xlabel("test support (entities, log)"); ax.set_ylabel("F1 (exact span)"); ax.set_ylim(-0.05, 1.05)
ax.set_title("NER per-class F1 vs support (historical, unverified)", fontsize=9)
fig.text(0.01, -0.06, "Source: docs/models/evaluation-status.md s4 (report CSV not in checkout). QUANTITY n=1 is noise; FACILITY not reported.", fontsize=6.5, color=C["grey"])
save(fig, "fig5_ner_per_class_historical")
print("figures:", sorted(p.name for p in OUT.glob("*.png")))
