#!/usr/bin/env python
"""Joint-split integrity audit (preprint v0.4): v3 (per-task) vs JOINT partition, plus hold-outs.

Extends (does not edit) :mod:`ml.evaluation.audit_leakage_v3`: ``audit_view`` (exact / near-duplicate /
id / incident / id-suffix checks, statuses PASS / FAIL / RISK) is reused on every view.  New here:

* ``cross_task_contamination`` -- an INDEPENDENT check computed only from the materialised files:
  for every article id found in the relevance, event-type and evidence (news documents) files, the set
  of partitions it occupies across tasks; contaminated = more than one partition.  Not derived from
  the splitter's bookkeeping.
* ``group_straddle`` -- regroups the audited rows (exact + near-dup + id-suffix + incident +
  shared evidence sentence) and counts groups present in >1 partition.  NOTE this reuses the grouping
  code that built the split, so it is a consistency check; the pairwise checks inside ``audit_view``
  (``audit_leakage`` near-duplicate search, plain key masks) are the independent ones.
* hold-out checks: hold-out source/language/era absent from train+valid, no straddling group.

The report never claims leakage-free evaluation (``leakage_free_claim`` is always False here and the
residual risks are listed).  Output: JSON + CSV statistics + Markdown with numbers copied from the JSON.
"""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from ml.data_splits.grouping import partition_group_counts
from ml.data_splits.split_joint import (ENGLISH_SOURCES, HOLDOUT_DESIGNS, TEMPORAL_CUTOFF, article_groups,
                                        load_joint_frame)
from ml.evaluation.audit_leakage_v3 import PARTS, audit_view

TASK_FILES = {"relevance": "relevance", "event_type": "event_type", "evidence": "evidence"}
KEY_CHECKS = ("exact_text_duplicates", "near_duplicates", "id_overlap", "incident_cluster_overlap",
              "cross_source_prefix_duplicates", "conflicting_annotations")


def _jsonl(p) -> pd.DataFrame:
    with open(p, encoding="utf-8") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def load_views(private_dir) -> dict[str, dict[str, pd.DataFrame]]:
    P = Path(private_dir)
    return {t: {p: _jsonl(P / t / f"{p}.jsonl") for p in PARTS} for t in TASK_FILES}


def article_ids_by_task(views: dict) -> dict[str, dict[str, set]]:
    out = {}
    for t, parts in views.items():
        col = "document_id" if t == "evidence" else "article_id"
        out[t] = {}
        for p, d in parts.items():
            if t == "evidence":
                d = d[d["source"] == "newsintel"]
            out[t][p] = set(d[col])
    return out


def cross_task_contamination(ids: dict[str, dict[str, set]]) -> dict:
    """Independent check: article ids that sit in different partitions in different tasks."""
    where: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    for t, parts in ids.items():
        for p, s in parts.items():
            for a in s:
                where[a][t].add(p)
    multi_within = sum(1 for w in where.values() for ps in w.values() if len(ps) > 1)
    contaminated = [a for a, w in where.items() if len(set().union(*w.values())) > 1]
    pair: dict = {}
    tasks = list(ids)
    for i, ta in enumerate(tasks):
        for tb in tasks[i + 1:]:
            m = {}
            for pa in PARTS:
                for pb in PARTS:
                    if pa == pb:
                        continue
                    n = len(ids[ta][pa] & ids[tb][pb])
                    if n:
                        m[f"{ta}:{pa} & {tb}:{pb}"] = n
            pair[f"{ta}|{tb}"] = {"articles_in_different_partitions": sum(m.values()), "detail": m}
    return {"articles_seen": len(where), "articles_in_more_than_one_task": sum(1 for w in where.values() if len(w) > 1),
            "articles_in_more_than_one_partition_within_one_task": multi_within,
            "contaminated_articles": len(contaminated), "contaminated_article_ids_sample": sorted(contaminated)[:10],
            "pairwise": pair}


def group_straddle(parts: dict[str, pd.DataFrame], frx: pd.DataFrame, ev: pd.DataFrame | None) -> dict:
    """Regroup the audited rows; count groups present in >1 partition (see module note on independence)."""
    ids, pidx = [], []
    for k, p in enumerate(PARTS):
        if p in parts:
            ids += parts[p]["article_id"].tolist()
            pidx += [k] * len(parts[p])
    sub = frx.loc[ids].reset_index(drop=True)
    gr = article_groups(sub, ev)
    return {"rows": len(ids), "groups": gr.n_groups, **partition_group_counts(gr.group_of, np.array(pidx)),
            "grouping": {k: gr.stats[k] for k in ("near_pairs_merged", "groups_size_gt1", "largest_group_rows")}}


def _article_audit(kind: str, parts: dict, frx: pd.DataFrame) -> dict:
    frames = {p: frx.loc[d["article_id"].tolist()] for p, d in parts.items()}
    a = audit_view(kind, frames)
    return {"splits": a["splits"], "failing": a["overall"]["failing"],
            "checks": {k: {"status": a["checks"][k]["status"], "counts": a["checks"][k]["counts"]} for k in KEY_CHECKS}}


def _evidence_audit(parts: dict) -> dict:
    a = audit_view("evidence", parts)
    keep = ("sentence_overlap", "near_duplicates", "id_overlap", "conflicting_annotations")
    return {"splits": a["splits"], "failing": a["overall"]["failing"],
            "checks": {k: {"status": a["checks"][k]["status"], "counts": a["checks"][k]["counts"]} for k in keep}}


# --------------------------------------------------------------------------- statistics
def stats_rows(scope: str, version: str, views: dict) -> list[dict]:
    rows = []

    def add(task, p, dim, key, val):
        rows.append({"scope": scope, "version": version, "task": task, "partition": p, "dimension": dim,
                     "key": key, "value": val})
    for task, parts in views.items():
        for p, d in parts.items():
            add(task, p, "size", "rows", len(d))
            if task == "evidence":
                add(task, p, "size", "documents", d["document_id"].nunique())
                add(task, p, "label", "label=1", int((d["label"].astype(int) == 1).sum()))
                for k, v in Counter(d["source"]).items():
                    add(task, p, "source", k, v)
                for k, v in Counter(d["language"].fillna("unknown")).items():
                    add(task, p, "language", k, v)
                add(task, p, "size", "news_documents", d.loc[d["source"] == "newsintel", "document_id"].nunique())
            else:
                add(task, p, "label", "relevant=1", int(d["relevant"].astype(int).sum()))
                for t in ("has_accident", "has_disaster", "has_crime", "has_crop_report"):
                    add(task, p, "label", t, int(d[t].astype(int).sum()))
                for k, v in Counter(d["combo"]).items():
                    add(task, p, "combo", k, v)
                for k, v in Counter(d["language"].fillna("unknown")).items():
                    add(task, p, "language", k, v)
                for k, v in Counter(d["source"].fillna("unknown")).items():
                    add(task, p, "source", k, v)
    return rows


# --------------------------------------------------------------------------- hold-out checks
def holdout_checks(design: str, parts: dict, fr: pd.DataFrame, frx: pd.DataFrame, ev) -> dict:
    tr = frx.loc[pd.concat([parts["train"], parts["valid"]])["article_id"]]
    te = frx.loc[parts["test"]["article_id"]]
    out: dict = {"sizes": {p: len(d) for p, d in parts.items()}}
    if design == "H1_source":
        out["holdout_source_rows_in_train_or_valid"] = int((tr["source"] == "bdnews24").sum())
        out["test_sources"] = dict(Counter(te["source"]))
    elif design == "H2_language_source":
        out["english_source_rows_in_train_or_valid"] = int(tr["source"].isin(ENGLISH_SOURCES).sum())
        out["test_non_english_source_rows"] = int((~te["source"].isin(ENGLISH_SOURCES)).sum())
    else:
        ptr = pd.to_datetime(tr["published_at"], utc=True)
        pte = pd.to_datetime(te["published_at"], utc=True)
        out["train_valid_rows_published_on_or_after_cutoff"] = int((ptr >= TEMPORAL_CUTOFF).sum())
        out["train_valid_rows_with_unknown_date"] = int(ptr.isna().sum())
        out["test_rows_before_cutoff_or_unknown"] = int(((pte < TEMPORAL_CUTOFF) | pte.isna()).sum())
    out["source_mix"] = {p: dict(Counter(frx.loc[d["article_id"], "source"])) for p, d in parts.items()}
    out["language_mix"] = {p: dict(Counter(frx.loc[d["article_id"], "language"].fillna("unknown"))) for p, d in parts.items()}
    out["article_audit"] = _article_audit("relevance", parts, frx)
    out["group_straddle"] = group_straddle(parts, frx, ev)
    return out


# --------------------------------------------------------------------------- driver
def run_audit(source_root, private_dir, v3_dir, out_dir, manifest_dir=None) -> int:
    from ml.data_splits import io as sio
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fr, _ = load_joint_frame(source_root)
    frx = fr.set_index("article_id", drop=False)
    ev_all = sio.load_rows(source_root, "evidence")
    versions = {"v3": load_views(v3_dir), "joint": load_views(private_dir)}
    report: dict = {"schema_version": 1, "tool": "ml.evaluation.audit_joint", "seed": 13,
                    "leakage_free_claim": False,
                    "leakage_free_claim_reason": "never asserted: NER/RE news rows are unlinked to articles, the incident "
                    "key is a heuristic, no temporal control in the random split; see residual_risks.",
                    "versions": {}}
    srows: list[dict] = []
    for v, views in versions.items():
        ids = article_ids_by_task(views)
        rep = {"cross_task": cross_task_contamination(ids), "tasks": {}}
        for t in ("relevance", "event_type"):
            rep["tasks"][t] = {"audit": _article_audit(t, views[t], frx),
                               "group_straddle": group_straddle(views[t], frx, ev_all)}
        rep["tasks"]["evidence"] = {"audit": _evidence_audit(views["evidence"])}
        # evidence news documents vs relevance partitions, restricted to the article universe
        report["versions"][v] = rep
        srows += stats_rows("random_split", v, views)
        print(v, "contaminated:", rep["cross_task"]["contaminated_articles"])
    # evidence retention (news rows) v3 vs joint
    ev_ret = {}
    for v, views in versions.items():
        ev_ret[v] = {p: {"rows": len(d), "news_rows": int((d["source"] == "newsintel").sum()),
                         "news_documents": int(d.loc[d["source"] == "newsintel", "document_id"].nunique())}
                     for p, d in views["evidence"].items()}
        tot_news = int((ev_all["source"] == "newsintel").sum())
        ev_ret[v]["news_rows_dropped_vs_original"] = tot_news - sum(x["news_rows"] for x in ev_ret[v].values() if isinstance(x, dict) and "news_rows" in x)
        ev_ret[v]["all_rows_dropped_vs_original"] = len(ev_all) - sum(len(d) for d in views["evidence"].values())
    report["evidence_retention"] = ev_ret
    # hold-outs
    hr = {}
    for d in HOLDOUT_DESIGNS:
        hp = Path(private_dir) / "holdouts" / d
        if not hp.exists():
            continue
        parts = {t: {p: _jsonl(hp / t / f"{p}.jsonl") for p in PARTS} for t in ("relevance", "event_type")}
        hr[d] = holdout_checks(d, parts["relevance"], fr, frx, ev_all)
        hr[d]["event_type_sizes"] = {p: len(x) for p, x in parts["event_type"].items()}
        srows += stats_rows(d, "holdout", parts)
    report["holdouts"] = hr
    report["residual_risks"] = RESIDUAL_RISKS
    (out / "joint_split_audit.json").write_text(json.dumps(report, indent=1, default=int) + "\n", encoding="utf-8")
    with open(out / "joint_split_statistics.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["scope", "version", "task", "partition", "dimension", "key", "value"])
        w.writeheader()
        w.writerows(srows)
    (out / "JOINT_SPLIT_INTEGRITY.md").write_text(render_md(report), encoding="utf-8")
    print("wrote", out)
    return 0


RESIDUAL_RISKS = [
    "NER and RE news-domain rows carry no article ids: they cannot be linked to the joint article partition. Their v3 "
    "splits are unchanged and an NER/RE test sentence may come from an article that is a relevance/event/evidence TRAIN article.",
    "Incident grouping is a heuristic (type|subtype|geonames id|published date; resolved location AND known date only). "
    "Events without a resolved location/date are not linked; the same real-world incident reported with a different "
    "date, place gazetteer id or subtype is not grouped.",
    "The random joint split has NO temporal or source control: the same sources, authors and boilerplate appear in train and test. "
    "Source/temporal hold-outs (H1-H3) are the only out-of-distribution estimates, and they are confounded (see HOLDOUT_EXPERIMENTS.md).",
    "Near-duplicate detection uses 5-word shingles with Jaccard >= 0.8; paraphrased / translated copies (e.g. a Bengali story and its "
    "English rewrite) are not detected.",
    "Public evidence documents (FEVER / HotpotQA / Re-DocRED) have no original-partition tags; sentence-level overlap is controlled "
    "(group + filter policy), but topical overlap between documents is not.",
    "Labels are silver (LLM teacher) for relevance / event type / evidence: shared teacher errors affect train and test alike.",
    "Dropped evidence rows (filter policy) slightly change the evidence test distribution; counts are reported.",
    "The teacher's Pass-1 article set is itself a filtered sample (prefilter survivors), so results do not describe the raw news stream.",
]


def _g(d, *path, default=None):
    for p in path:
        if not isinstance(d, dict) or p not in d:
            return default
        d = d[p]
    return d


def render_md(r: dict) -> str:
    v3, jt = r["versions"]["v3"], r["versions"]["joint"]
    L = ["# Joint article-level split: integrity report (v0.4)", "",
         "Generated by `python -m ml.data_splits.joint_cli audit` (`ml/evaluation/audit_joint.py`). Numbers below are copied from "
         "`joint_split_audit.json`. **This report does not claim leakage-free evaluation**; residual risks are listed at the end.", "",
         "## 1. Cross-task contamination (independent check from materialised files)", "",
         "An article is *contaminated* if it occupies different partitions in different tasks (relevance, event-type, evidence news documents).", "",
         "| version | articles seen | contaminated articles | relevance vs evidence | event_type vs evidence | relevance vs event_type |",
         "|---|---|---|---|---|---|"]
    for name, x in (("v3 (per-task)", v3), ("joint", jt)):
        ct = x["cross_task"]
        pw = ct["pairwise"]
        L.append(f"| {name} | {ct['articles_seen']} | **{ct['contaminated_articles']}** | "
                 f"{pw['relevance|evidence']['articles_in_different_partitions']} | "
                 f"{pw['event_type|evidence']['articles_in_different_partitions']} | "
                 f"{pw['relevance|event_type']['articles_in_different_partitions']} |")
    L += ["", "v3 detail (relevance partition & evidence partition of the same article):", ""]
    for k, n in v3["cross_task"]["pairwise"]["relevance|evidence"]["detail"].items():
        L.append(f"- {k}: {n}")
    L += ["", "## 2. Cross-partition groups and key overlaps (relevance / event type)", "",
          "Pairwise checks reuse `audit_leakage_v3.audit_view` (independent of the splitter); `groups straddling` regroups rows with the "
          "splitter's grouping code (consistency check).", "",
          "| version | task | exact-text | near-dup | id | incident | id-suffix | conflicting | groups straddling >1 partition |",
          "|---|---|---|---|---|---|---|---|---|"]
    for name, x in (("v3", v3), ("joint", jt)):
        for t in ("relevance", "event_type"):
            c = x["tasks"][t]["audit"]["checks"]
            L.append(f"| {name} | {t} | {c['exact_text_duplicates']['status']} | {c['near_duplicates']['status']} "
                     f"({_g(c['near_duplicates'], 'counts', 'pairs')} pairs) | {c['id_overlap']['status']} | "
                     f"{c['incident_cluster_overlap']['status']} "
                     f"({_g(c['incident_cluster_overlap'], 'counts', 'incident_keys_in_multiple_partitions')} keys) | "
                     f"{c['cross_source_prefix_duplicates']['status']} | {c['conflicting_annotations']['status']} | "
                     f"{x['tasks'][t]['group_straddle']['groups_in_more_than_one_partition']} |")
    L += ["", "## 3. Evidence (all rows, news + public)", "",
          "| version | sentence-overlap | near-dup sentences (pairs) | document-id overlap |", "|---|---|---|---|"]
    for name, x in (("v3", v3), ("joint", jt)):
        c = x["tasks"]["evidence"]["audit"]["checks"]
        so = c["sentence_overlap"]["counts"]["evidence_len_split"] if "evidence_len_split" in c["sentence_overlap"]["counts"] else {}
        ge = {p: so[p]["rows_key_in_other_partition_len_ge_min_chars"] for p in so}
        L.append(f"| {name} | {c['sentence_overlap']['status']} (rows >=30 chars with key in another partition: {ge}) | "
                 f"{c['near_duplicates']['status']} ({_g(c['near_duplicates'], 'counts', 'pairs')}) | {c['id_overlap']['status']} |")
    L += ["", "Evidence rows retained (news = `source == newsintel`):", "",
          "| version | partition | rows | news rows | news documents |", "|---|---|---|---|---|"]
    for name in ("v3", "joint"):
        for p in PARTS:
            e = r["evidence_retention"][name][p]
            L.append(f"| {name} | {p} | {e['rows']} | {e['news_rows']} | {e['news_documents']} |")
    for name in ("v3", "joint"):
        e = r["evidence_retention"][name]
        L.append(f"\n{name}: news rows dropped vs original = {e['news_rows_dropped_vs_original']}; all rows dropped = {e['all_rows_dropped_vs_original']}.")
    L += ["", "## 4. Sizes per partition", "", "| version | task | train | valid | test |", "|---|---|---|---|---|"]
    for name, x in (("v3", v3), ("joint", jt)):
        for t in ("relevance", "event_type", "evidence"):
            s = x["tasks"][t]["audit"]["splits"]
            L.append(f"| {name} | {t} | {s['train']} | {s['valid']} | {s['test']} |")
    L += ["", "Class balance, language and source mixes per partition: `joint_split_statistics.csv`.", "",
          "## 5. Hold-out integrity", "",
          "| design | train | valid | test | straddling groups | exact/near/id/incident/suffix status | designed-absence check |", "|---|---|---|---|---|---|---|"]
    for d, h in r.get("holdouts", {}).items():
        c = h["article_audit"]["checks"]
        absent = {k: v for k, v in h.items() if k.endswith(("in_train_or_valid", "non_english_source_rows",
                                                           "on_or_after_cutoff", "before_cutoff_or_unknown", "unknown_date"))}
        L.append(f"| {d} | {h['sizes']['train']} | {h['sizes']['valid']} | {h['sizes']['test']} | "
                 f"{h['group_straddle']['groups_in_more_than_one_partition']} | "
                 f"{'/'.join(c[k]['status'] for k in ('exact_text_duplicates', 'near_duplicates', 'id_overlap', 'incident_cluster_overlap', 'cross_source_prefix_duplicates'))} | {absent} |")
    L += ["", "## 6. Residual risks (not removed by this split)", ""]
    L += [f"{i + 1}. {t}" for i, t in enumerate(r["residual_risks"])]
    L.append("")
    return "\n".join(L)
