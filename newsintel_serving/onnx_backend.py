"""ONNX inference backends — torch-free model runners for CPU serving.

Each wraps an ``onnxruntime`` session + tokenizer and turns logits into the
decision its manifest declares. ``onnxruntime`` is imported lazily so importing
this module never requires it (tests inject fakes instead).

Models exported by the training notebooks take ``input_ids`` + ``attention_mask``
and return ``logits``; that's the only shape assumed here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _session(onnx_path: Path):
    import onnxruntime as ort  # lazy — only needed at real deploy
    return ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])


def _pick_onnx(bundle_dir: Path, manifest: dict) -> Path:
    """Prefer INT8, fall back to fp32."""
    arts = manifest.get("artifacts", {})
    for key in ("onnx_int8", "onnx_fp32"):
        if key in arts and (bundle_dir / arts[key]).exists():
            return bundle_dir / arts[key]
    for cand in ("model_int8.onnx", "model.onnx"):
        if (bundle_dir / cand).exists():
            return bundle_dir / cand
    raise FileNotFoundError(f"no ONNX graph in {bundle_dir}")


class OnnxTextModel:
    """Sequence / pair classifier (relevance, event_type, evidence, re)."""

    def __init__(self, session, tokenizer, manifest):
        self.session = session
        self.tokenizer = tokenizer
        self.manifest = manifest
        self.max_length = int(manifest.get("max_length", 256))
        self.labels = list(manifest.get("labels") or [])
        self.thresholds = manifest.get("thresholds")

    @classmethod
    def from_bundle(cls, bundle_dir, manifest):
        from transformers import AutoTokenizer
        bundle_dir = Path(bundle_dir)
        tok = AutoTokenizer.from_pretrained(str(bundle_dir))
        return cls(_session(_pick_onnx(bundle_dir, manifest)), tok, manifest)

    def _logits(self, texts, pairs=None, batch=32):
        out = []
        names = {i.name for i in self.session.get_inputs()}
        for s in range(0, len(texts), batch):
            a = texts[s:s + batch]
            b = pairs[s:s + batch] if pairs is not None else None
            enc = self.tokenizer(a, b, return_tensors="np", truncation=True,
                                 max_length=self.max_length, padding=True)
            feed = {k: v for k, v in enc.items() if k in names}
            out.append(self.session.run(None, feed)[0])
        return np.concatenate(out) if out else np.zeros((0, max(len(self.labels), 2)))

    # -- task heads --------------------------------------------------------- #
    def relevance_score(self, text) -> float:
        return float(_softmax(self._logits([text]))[0, 1])

    def event_types(self, text):
        """(fired_types, {label: prob}) using per-label sigmoid + thresholds."""
        probs = _sigmoid(self._logits([text]))[0]
        pmap = {l: float(probs[i]) for i, l in enumerate(self.labels)}
        thr = self.thresholds or {l: 0.5 for l in self.labels}
        fired = [l for l in self.labels if pmap[l] >= thr.get(l, 0.5)]
        return fired, pmap

    def pair_scores(self, conds, sents):
        return _softmax(self._logits(sents, pairs=conds))[:, 1]

    def seq_relation(self, text):
        probs = _softmax(self._logits([text]))[0]
        i = int(probs.argmax())
        label = self.labels[i] if i < len(self.labels) else str(i)
        return {"relation": label, "score": round(float(probs[i]), 4)}


class OnnxTokenModel:
    """Token classifier (NER) → HF-pipeline-shaped spans, torch-free.

    Uses the fast tokenizer's offset mapping to turn per-token BIO argmax into
    character spans, grouping consecutive same-type tokens (aggregation='first').
    """

    def __init__(self, session, tokenizer, manifest):
        self.session = session
        self.tokenizer = tokenizer
        self.manifest = manifest
        self.max_length = int(manifest.get("max_length", 256))
        self.labels = list(manifest.get("labels") or [])

    @classmethod
    def from_bundle(cls, bundle_dir, manifest):
        from transformers import AutoTokenizer
        bundle_dir = Path(bundle_dir)
        tok = AutoTokenizer.from_pretrained(str(bundle_dir), use_fast=True)
        return cls(_session(_pick_onnx(bundle_dir, manifest)), tok, manifest)

    def entities(self, sentence: str) -> list[dict]:
        enc = self.tokenizer(sentence, return_offsets_mapping=True, return_tensors="np",
                             truncation=True, max_length=self.max_length)
        offsets = enc.pop("offset_mapping")[0]
        names = {i.name for i in self.session.get_inputs()}
        feed = {k: v for k, v in enc.items() if k in names}
        logits = self.session.run(None, feed)[0][0]        # [seq, n_labels]
        ids = logits.argmax(-1)
        scores = _softmax(logits)
        spans, cur = [], None
        for ti, (s, e) in enumerate(offsets):
            if s == e:                                       # special token
                continue
            lab = self.labels[ids[ti]] if ids[ti] < len(self.labels) else "O"
            sc = float(scores[ti, ids[ti]])
            if lab == "O":
                cur = None
                continue
            bio, _, etype = lab.partition("-")
            etype = etype or bio
            if cur and cur["type"] == etype and bio != "B":
                cur["end"] = int(e)
                cur["score"] = min(cur["score"], sc)
            else:
                cur = {"type": etype, "start": int(s), "end": int(e), "score": sc}
                spans.append(cur)
        return [{"word": sentence[sp["start"]:sp["end"]], "entity_group": sp["type"],
                 "start": sp["start"], "end": sp["end"], "score": round(sp["score"], 4)}
                for sp in spans]
