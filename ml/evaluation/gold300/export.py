"""Blinded annotator export + private key + Label Studio artifacts.

The annotator file is built from a WHITELIST of keys, article ids are opaque
hashes, rows are shuffled with the seed, and stratum / pool / group / silver
columns live only in the private key file.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import unicodedata
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

from ml.evaluation.gold300.common import (
    ALL_TYPES, ANNOTATOR_EXPORT_KEYS, COUNT_FIELDS, ENTITY_TYPES, RELATIONS,
    read_records, write_json, write_jsonl,
)


def opaque_id(original: str, salt: str) -> str:
    return "g300-" + hashlib.sha256(f"{salt}:{original}".encode()).hexdigest()[:12]


def empty_annotation() -> dict[str, Any]:
    return {"event_present": None, "event_types": [], "location": None, "event_date": None,
            "counts": {k: None for k in COUNT_FIELDS}, "evidence_spans": [], "entities": [],
            "relations": [], "notes": ""}


def assert_blinded(rows: list[dict[str, Any]]) -> None:
    """Raise if any annotator-facing row carries a key outside the whitelist."""
    for r in rows:
        extra = set(r) - ANNOTATOR_EXPORT_KEYS
        if extra:
            raise AssertionError(f"annotator export leaks keys: {sorted(extra)}")


def build_export(selection: list[dict[str, Any]], split: str, seed: int,
                 salt: str = "gold300") -> tuple[list[dict], dict[str, dict]]:
    """Returns (annotator_rows, private_key). Body/title are NFC-normalised ONCE here;
    the exported body is the canonical text all offsets refer to."""
    rows, key = [], {}
    sel = [s for s in selection if s["split"] == split]
    if not sel:
        raise ValueError(f"no rows for split={split!r}")
    for s in sel:
        aid = opaque_id(s["article_id"], salt)
        body = unicodedata.normalize("NFC", s["body"])
        title = unicodedata.normalize("NFC", s.get("title") or "")
        rows.append({"article_id": aid, "title": title, "body": body,
                     "language": s["language"], **empty_annotation()})
        key[aid] = {"original_article_id": s["article_id"], "split": split,
                    "stratum": s["stratum"], "pool": s["pool"], "group_id": s["group_id"],
                    "silver": s.get("silver", {}),
                    "body_changed_by_nfc": body != s["body"],
                    "label_provenance": "silver_or_rule_stratum_not_gold"}
    random.Random(f"{seed}:export:{split}").shuffle(rows)
    assert_blinded(rows)
    return rows, key


def labelstudio_config() -> str:
    """Label Studio labeling config (XML). Offsets in LS are UTF-16 units; see usage note."""
    def labels(name: str, vals: list[str]) -> str:
        return "\n".join(f'    <Label value={quoteattr(v)}/>' for v in vals)

    ev = [f"EVIDENCE:{t}" for t in ALL_TYPES]
    ent = [f"ENT:{t}" for t in ENTITY_TYPES]
    rel = "\n".join(f'    <Relation value={quoteattr(r)}/>' for r in RELATIONS if r != "NO_RELATION")
    return f"""<View>
  <Header value="$title"/>
  <Text name="text" value="$text"/>
  <Choices name="event_present" toName="text" choice="single" required="true">
    <Choice value="yes"/><Choice value="no"/>
  </Choices>
  <Choices name="event_types" toName="text" choice="multiple">
{chr(10).join(f'    <Choice value={quoteattr(t)}/>' for t in ALL_TYPES)}
  </Choices>
  <Labels name="spans" toName="text">
{labels("spans", ev + ent)}
  </Labels>
  <Relations>
{rel}
  </Relations>
  <TextArea name="location" toName="text" rows="1" placeholder="location text copied from the article"/>
  <TextArea name="event_date" toName="text" rows="1" placeholder="YYYY-MM-DD, or empty"/>
{chr(10).join(f'  <TextArea name="{c}" toName="text" rows="1" placeholder="integer or empty"/>' for c in COUNT_FIELDS)}
  <TextArea name="notes" toName="text" rows="2"/>
</View>
"""


def labelstudio_tasks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"data": {"article_id": r["article_id"], "title": r["title"], "text": r["body"],
                      "language": r["language"]}} for r in rows]


def write_export(selection_path: str, split: str, out_dir: str, key_out: str,
                 seed: int, salt: str = "gold300") -> dict[str, Any]:
    out, kout = Path(out_dir).resolve(), Path(key_out).resolve()
    if out in kout.parents or out == kout.parent:
        raise ValueError("key file must live OUTSIDE the annotator export directory")
    rows, key = build_export(read_records(selection_path), split, seed, salt)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / f"annotator_{split}.jsonl", rows)
    with open(out / f"annotator_{split}.csv", "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        cols = ["article_id", "title", "body", "language", "event_present", "event_types",
                "location", "event_date", *COUNT_FIELDS, "evidence_spans", "entities",
                "relations", "notes"]
        w.writerow(cols)
        for r in rows:  # annotation columns start empty; JSON-encoded lists when filled
            w.writerow([r["article_id"], r["title"], r["body"], r["language"]] + [""] * (len(cols) - 4))
    (out / "labelstudio_config.xml").write_text(labelstudio_config(), encoding="utf-8")
    write_json(out / f"labelstudio_tasks_{split}.json", labelstudio_tasks(rows))
    schema_doc = Path(__file__).with_name("ANNOTATION_SCHEMA.md")
    if schema_doc.exists():
        (out / "ANNOTATION_SCHEMA.md").write_text(schema_doc.read_text(encoding="utf-8"),
                                                  encoding="utf-8")
    write_json(kout, {"warning": "PRIVATE: never share with annotators; silver/rule info, not gold",
                      "split": split, "articles": key})
    return {"split": split, "n": len(rows), "export_dir": str(out), "key": str(kout)}
