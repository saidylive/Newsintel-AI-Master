"""Annotation validation: exact offsets, schema, completeness, per-annotator report.

Offset policy: span text must equal ``body[start:end]`` (Python code points) with
NO normalization of either side. The exported body is NFC (normalised once at
export); annotation tools must not alter it. Bengali pitfalls reported as
WARNINGS (not errors): boundary inside a combining-mark / ZWJ/ZWNJ / virama
cluster, non-NFC bodies, non-BMP characters (UTF-16 offset drift in browser tools).
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from ml.evaluation.gold300.common import (
    ALL_TYPES, COUNT_FIELDS, ENTITY_TYPES, RELATIONS, read_records,
)

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BAD_ID = re.compile(r"llm|silver|model|gpt|rule|claude|groq|auto", re.I)
VIRAMA = "\u09cd"
ZW = {"\u200c", "\u200d"}


@dataclass(slots=True, frozen=True)
class Issue:
    severity: str  # error | warning
    code: str
    article_id: str
    annotator_id: str
    detail: str


def _combining(ch: str) -> bool:
    return unicodedata.category(ch).startswith("M") or ch in ZW


def boundary_warnings(body: str, start: int, end: int) -> list[str]:
    out = []
    if start < len(body) and _combining(body[start]):
        out.append("start_inside_cluster")
    if start > 0 and body[start - 1] == VIRAMA:
        out.append("start_after_virama")
    if end < len(body) and _combining(body[end]):
        out.append("end_inside_cluster")
    if end > 0 and body[end - 1] == VIRAMA:
        out.append("end_after_virama")
    return out


def _check_span(a: dict, s: Any, body: str, kind: str, enum: tuple[str, ...], enum_key: str,
                issues: list[Issue], aid: str, who: str) -> None:
    def err(code, detail): issues.append(Issue("error", code, aid, who, f"{kind}: {detail}"))
    if not isinstance(s, dict):
        return err("span_not_object", repr(s)[:60])
    st, en, tx = s.get("start"), s.get("end"), s.get("text")
    if not (isinstance(st, int) and isinstance(en, int)) or isinstance(st, bool) or isinstance(en, bool):
        return err("span_offsets_not_int", f"{st!r},{en!r}")
    if not (0 <= st < en <= len(body)):
        return err("span_out_of_range", f"[{st},{en}) len={len(body)}")
    if tx != body[st:en]:
        nfc = isinstance(tx, str) and unicodedata.normalize("NFC", tx) == unicodedata.normalize("NFC", body[st:en])
        return err("span_text_mismatch",
                   f"[{st},{en}) {'equal only after NFC (combining-order/normalization drift)' if nfc else 'differs'}: "
                   f"{tx!r} != {body[st:en]!r}")
    if s.get(enum_key) not in enum:
        err("span_bad_label", f"{enum_key}={s.get(enum_key)!r}")
    for w in boundary_warnings(body, st, en):
        issues.append(Issue("warning", w, aid, who, f"{kind} [{st},{en}) {tx!r}"))


def validate_annotation(ann: dict[str, Any], article: dict[str, Any] | None) -> list[Issue]:
    aid, who = str(ann.get("article_id")), str(ann.get("annotator_id") or "")
    issues: list[Issue] = []
    err = lambda c, d: issues.append(Issue("error", c, aid, who, d))  # noqa: E731
    if not who:
        err("missing_annotator_id", "")
    elif _BAD_ID.search(who):
        err("suspicious_annotator_id", f"{who!r} looks non-human; gold must be human")
    if article is None:
        err("unknown_article_id", "not in export")
        return issues
    body = article["body"]
    if unicodedata.normalize("NFC", body) != body:
        issues.append(Issue("warning", "body_not_nfc", aid, who, "exported body is not NFC"))
    if any(ord(c) > 0xFFFF for c in body):
        issues.append(Issue("warning", "non_bmp_chars", aid, who,
                            "UTF-16 tools (Label Studio) will drift offsets"))
    ep, types = ann.get("event_present"), ann.get("event_types")
    if not isinstance(ep, bool):
        err("event_present_missing", repr(ep))
    if not isinstance(types, list) or any(t not in ALL_TYPES for t in types or []):
        err("bad_event_types", repr(types))
        types = []
    if len(set(types)) != len(types):
        err("duplicate_event_types", repr(types))
    if ep is True and not types:
        err("event_without_type", "event_present=true but event_types empty")
    if ep is False and types:
        err("type_without_event", f"event_present=false but event_types={types}")
    loc = ann.get("location")
    if loc is not None and (not isinstance(loc, str) or loc not in body):
        issues.append(Issue("warning", "location_not_in_body", aid, who, repr(loc)))
    d = ann.get("event_date")
    if d is not None and not (isinstance(d, str) and _DATE.match(d)):
        err("bad_date_format", repr(d))
    counts = ann.get("counts")
    if not isinstance(counts, dict) or set(counts) - set(COUNT_FIELDS):
        err("bad_counts", repr(counts))
    else:
        for k, v in counts.items():
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                err("bad_count_value", f"{k}={v!r}")
    ev = ann.get("evidence_spans") or []
    for s in ev:
        _check_span(ann, s, body, "evidence", ALL_TYPES, "event_type", issues, aid, who)
    for t in types:
        if not any(isinstance(s, dict) and s.get("event_type") == t for s in ev):
            issues.append(Issue("warning", "type_without_evidence", aid, who, t))
    if ep is False and (ev or ann.get("entities") or ann.get("relations")):
        err("annotations_on_no_event", "spans/entities/relations present although event_present=false")
    ents = ann.get("entities") or []
    for s in ents:
        _check_span(ann, s, body, "entity", ENTITY_TYPES, "type", issues, aid, who)
    for r in ann.get("relations") or []:
        ok = isinstance(r, dict) and all(isinstance(r.get(k), int) and 0 <= r[k] < len(ents)
                                         for k in ("head", "tail"))
        if not ok:
            err("bad_relation_index", repr(r)[:80])
        elif r.get("relation") not in RELATIONS or r.get("relation") == "NO_RELATION":
            err("bad_relation_label", repr(r.get("relation")))
    return issues


def validate_file(ann_path: str, export_path: str) -> dict[str, Any]:
    arts = {a["article_id"]: a for a in read_records(export_path)}
    anns = read_records(ann_path)
    issues: list[Issue] = []
    seen = Counter()
    per: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "errors": Counter(),
                                                          "warnings": Counter(), "articles": set()})
    for a in anns:
        key = (a.get("article_id"), a.get("annotator_id"))
        seen[key] += 1
        found = validate_annotation(a, arts.get(a.get("article_id")))
        if seen[key] > 1:
            found.append(Issue("error", "duplicate_annotation", str(key[0]), str(key[1]), ""))
        issues += found
        p = per[str(a.get("annotator_id"))]
        p["n"] += 1
        p["articles"].add(a.get("article_id"))
        for i in found:
            p["errors" if i.severity == "error" else "warnings"][i.code] += 1
    report = {"n_annotations": len(anns), "n_export_articles": len(arts),
              "n_errors": sum(i.severity == "error" for i in issues),
              "n_warnings": sum(i.severity == "warning" for i in issues), "annotators": {}}
    for who, p in sorted(per.items()):
        missing = len(arts) - len(p["articles"] & set(arts))
        report["annotators"][who] = {
            "annotated": p["n"], "export_articles_not_annotated": missing,
            "completeness": round(len(p["articles"] & set(arts)) / max(len(arts), 1), 4),
            "errors": dict(p["errors"]), "warnings": dict(p["warnings"])}
    report["issues"] = [asdict(i) for i in issues]
    return report
