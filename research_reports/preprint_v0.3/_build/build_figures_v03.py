import json, csv, pathlib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = pathlib.Path(__file__).resolve().parents[1]; FIG = OUT / "figures"; FIG.mkdir(exist_ok=True); PX = "<SCRATCH>/proxy/"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
C = {"b": "#2b6cb0", "o": "#dd6b20", "g": "#718096", "r": "#c53030"}
def save(fig, n):
    for e in ("pdf", "svg", "png"): fig.savefig(FIG / f"{n}.{e}", bbox_inches="tight")
    plt.close(fig)
# F1 cross-split overlap before/after (RECOMPUTED, audit numbers)
labs = ["NER\n(token-seq dup\nin train)", "RE\n(sentence in\ntrain)", "RE\n(sentence+head+tail\nin train)", "Evidence\n(sentence in\ntrain)", "Relevance\n(near-dup in\ntrain)", "Event type\n(near-dup in\ntrain)"]
orig = [17.44, 97.12, 17.40, 14.09, 0.53, 0.18]; v3 = [0, 0, 0, 0, 0, 0]
fig, ax = plt.subplots(figsize=(7.4, 3.2)); x = range(len(labs)); w = .38
ax.bar([i - w / 2 for i in x], orig, w, color=C["o"], label="original split"); ax.bar([i + w / 2 for i in x], v3, w, color=C["b"], label="v3 grouped split")
for i, v in enumerate(orig): ax.text(i - w / 2, v + 1.5, f"{v:g}%", ha="center", fontsize=7.5)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, fontsize=7.2); ax.set_ylabel("% of test rows"); ax.set_ylim(0, 108); ax.legend(frameon=False)
ax.set_title("Test rows whose key also occurs in training: original vs v3 (RECOMPUTED)", fontsize=9)
fig.text(0.01, -0.06, "Source: 04_POST_REMEDIATION_LEAKAGE_AUDIT.json. leakage_free_claim remains false: residual risks in 01_LEAKAGE_REMEDIATION_REPORT.md.", fontsize=6.5, color=C["g"]); save(fig, "fig1_leakage_before_after")
# F2 CPU proxy before/after with CIs
no, nv = (json.load(open(PX + f"ner_{v}.json")) for v in ("original", "v3")); ro, rv = (json.load(open(PX + f"re_{v}.json")) for v in ("original", "v3"))
items = [("NER entity-F1\n(all test)", no["test_all"]["f1"], no["test_all"]["ci95"]["f1"], nv["test_all"]["f1"], nv["test_all"]["ci95"]["f1"]),
         ("RE macro-F1\n(all test)", ro["test_all"]["macro_f1_supported_classes"], ro["test_all"]["ci95"]["macro_f1_supported_classes"], rv["test_all"]["macro_f1_supported_classes"], rv["test_all"]["ci95"]["macro_f1_supported_classes"])]
fig, ax = plt.subplots(figsize=(5.2, 3.2))
for i, (n, a, ca, b, cb) in enumerate(items):
    ax.errorbar(i - .12, a, yerr=[[a - ca[0]], [ca[1] - a]], fmt="o", color=C["o"], capsize=3, label="original split" if i == 0 else None)
    ax.errorbar(i + .12, b, yerr=[[b - cb[0]], [cb[1] - b]], fmt="s", color=C["b"], capsize=3, label="v3 grouped split" if i == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels([i[0] for i in items]); ax.set_ylim(0.4, 0.95); ax.set_ylabel("score (95% grouped-bootstrap CI)"); ax.legend(frameon=False)
ax.set_title("CPU proxy classifier, same model on both splits (NOT XLM-R)", fontsize=9)
fig.text(0.01, -0.08, "Test composition also changes between versions; see 07_COMPONENT_METRICS_BEFORE_AFTER.csv. Not a causal estimate of leakage removal.", fontsize=6.5, color=C["g"]); save(fig, "fig2_proxy_before_after")
# F3 evaluator protocol ladder
rows = list(csv.DictReader(open(OUT / "12_STRICT_RELAXED_EVALUATION.csv")))
def get(p, m, scope=None):
    if p == "P0_original" and m == "location_f1": m = "location_f1_exact"
    for r in rows:
        if r["protocol"] == p and r["metric"] == m and (scope is None or r["scope"] == scope): return float(r["value"]), float(r["ci_lo"] or "nan"), float(r["ci_hi"] or "nan")
protos = ["P0_original", "P1_strict_normalized", "P2_event_aligned_strict", "P3_relaxed"]; mets = [("field_match_rate", "Field match rate"), ("relation_f1", "Relation F1"), ("location_f1", "Location F1")]
fig, ax = plt.subplots(figsize=(7.2, 3.3)); w = .2; cols = [C["g"], C["o"], C["b"], "#2f855a"]
for j, p in enumerate(protos):
    vals = [get(p, m) for m, _ in mets]
    ax.bar([i + (j - 1.5) * w for i in range(3)], [v[0] for v in vals], w, color=cols[j], label=p.replace("_", " "), yerr=[[v[0] - v[1] for v in vals], [v[2] - v[0] for v in vals]], capsize=2, error_kw={"lw": .8})
ax.set_xticks(range(3)); ax.set_xticklabels([n for _, n in mets]); ax.set_ylabel("agreement with silver teacher"); ax.legend(frameon=False, fontsize=7, ncol=2)
ax.set_title("End-to-end scores depend on the evaluation protocol (RECOMPUTED, PROVISIONAL: no human validation yet)", fontsize=8.5)
fig.text(0.01, -0.06, "Protocol differences, not model improvements. 95% CI by bootstrap over articles. Source: 12_STRICT_RELAXED_EVALUATION.csv. Primary protocol recommended: P2 (to be confirmed by human review).", fontsize=6.3, color=C["g"]); save(fig, "fig3_evaluator_protocols")
# F4 evidence leak filtering
fe = json.load(open(OUT / "filtered_original_eval.json"))["evidence"]
labs = ["pooled (13,469)", "news-domain (7,555)", "FEVER (1,840)", "Re-DocRED (2,713)"]
o = [fe["original_all"]["f1"], fe["source=newsintel"]["original"]["f1"], fe["source=fever"]["original"]["f1"], fe["source=redocred"]["original"]["f1"]]
f = [fe["filtered_all"]["f1"], fe["source=newsintel"]["filtered"]["f1"], fe["source=fever"]["filtered"]["f1"], fe["source=redocred"]["filtered"]["f1"]]
fig, ax = plt.subplots(figsize=(6.4, 3.1)); x = range(4)
ax.bar([i - .19 for i in x], o, .38, color=C["o"], label="original test"); ax.bar([i + .19 for i in x], f, .38, color=C["b"], label="leaked rows removed")
for i in x: ax.text(i - .19, o[i] + .01, f"{o[i]:.3f}", ha="center", fontsize=7); ax.text(i + .19, f[i] + .01, f"{f[i]:.3f}", ha="center", fontsize=7)
ax.set_xticks(list(x)); ax.set_xticklabels(labs, fontsize=8); ax.set_ylim(0.4, 1.05); ax.set_ylabel("F1 @0.5 (published evidence model)"); ax.legend(frameon=False, loc="upper right")
ax.set_title("Evidence selector: removing sentence-overlap rows (RECOMPUTED)", fontsize=9)
fig.text(0.01, -0.06, "FEVER keeps only 40 of 1,840 rows after filtering (n tiny: 0.949 unreliable). News-domain score unchanged. Source: filtered_original_eval.json.", fontsize=6.5, color=C["g"]); save(fig, "fig4_evidence_leak_filter")
print(sorted(p.name for p in FIG.glob("*.png")))
