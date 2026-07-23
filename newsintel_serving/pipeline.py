"""ServingPipeline — the online funnel for one document.

Chains the trained models the same way notebook 00 does at batch time, but for a
single document on CPU: relevance gate → event-type router → (evidence) →
NER→RE→KG→JSON via the shared ``EventExtractor``. Model access is via injected
callables so this is testable without onnxruntime, and identical whether the
backend is ONNX or anything else.
"""
from __future__ import annotations

from newsintel_staging.extract import EventExtractor, split_sentences

# target attributes to rank sentences for, per event type (evidence stage)
TARGETS_BY_TYPE = {
    "accident": ["death_count", "injury_count", "vehicles_involved", "location"],
    "disaster": ["disaster_type", "death_count", "affected_count", "location"],
    "crime": ["crime_type", "arrested_by", "location"],
}


class ServingPipeline:
    """Inject model callables; call :meth:`process` per document.

    * ``relevance_fn(text) -> float`` + ``relevance_threshold``
    * ``event_type_fn(text) -> (fired_types, {label: prob})``
    * ``ner_fn(sentence) -> [entity dict]`` (required for real entities)
    * ``re_fn(sentence, head, tail) -> {relation, score} | None`` (optional)
    * ``evidence_model`` with ``.pair_scores(conds, sents)`` (optional)
    * ``known_entities`` — KG set for validation
    """

    def __init__(self, *, relevance_fn, relevance_threshold, event_type_fn,
                 ner_fn, re_fn=None, evidence_model=None, known_entities=frozenset()):
        self.relevance_fn = relevance_fn
        self.relevance_threshold = float(relevance_threshold)
        self.event_type_fn = event_type_fn
        self.ner_fn = ner_fn
        self.re_fn = re_fn
        self.evidence_model = evidence_model
        self.known_entities = set(known_entities or ())

    # -- evidence (optional) ------------------------------------------------ #
    def _evidence(self, text, event_type, top_k=3):
        if self.evidence_model is None:
            return []
        sents = split_sentences(text)[:40]
        if not sents:
            return []
        rows = []
        for tgt in TARGETS_BY_TYPE.get(event_type, ["location"]):
            cond = f"type: ATTRIBUTE | target: {tgt} | need:  | event: {event_type or ''}"
            scores = self.evidence_model.pair_scores([cond] * len(sents), sents)
            ranked = sorted(zip(sents, scores, strict=True), key=lambda x: -x[1])[:top_k]
            rows += [{"target": tgt, "sentence": s, "score": round(float(sc), 4)} for s, sc in ranked]
        return rows

    # -- main --------------------------------------------------------------- #
    def process(self, text, article_id="", source="", published_at="", *, with_evidence=False):
        """Run the full funnel for one document. Short-circuits at each gate."""
        p_rel = float(self.relevance_fn(text))
        if p_rel < self.relevance_threshold:
            return {"relevant": False, "p_relevant": round(p_rel, 4),
                    "reason": "below relevance threshold"}

        fired, probs = self.event_type_fn(text)
        probs = {k: round(float(v), 4) for k, v in probs.items()}
        if not fired:
            return {"relevant": True, "is_event": False, "p_relevant": round(p_rel, 4),
                    "event_type_probs": probs, "reason": "no event type fired"}

        primary = max(fired, key=lambda t: probs.get(t, 0.0))
        # fresh extractor per call → thread-safe (classifier_type is per-request)
        ex = EventExtractor(ner_fn=self.ner_fn, re_fn=self.re_fn,
                            known_entities=self.known_entities,
                            classifier_type={article_id: primary})
        event = ex.extract(text, article_id, source, published_at)
        event["p_relevant"] = round(p_rel, 4)
        event["predicted_types"] = fired
        event["event_type_probs"] = probs
        if with_evidence:
            event["selected_evidence"] = self._evidence(text, primary)
        return {"relevant": True, "is_event": True, "event": event}

    # -- factory ------------------------------------------------------------ #
    @classmethod
    def from_source(cls, *, models_root=None, namespace=None, revision=None, models=None):
        """Build from local bundles or pinned HF repos. Loads onnxruntime lazily."""
        from . import loader
        names = models or ["relevance", "event_type", "ner", "re", "evidence"]
        kw = {"known_entities": loader.load_known_entities(models_root)}
        for name in names:
            try:
                bundle_dir, manifest = loader.resolve_bundle(
                    name, models_root=models_root, namespace=namespace, revision=revision)
                kw.update(loader.build_callables(name, bundle_dir, manifest))
            except Exception as exc:
                if name in ("relevance", "event_type", "ner"):
                    raise RuntimeError(f"required model '{name}' failed to load: {exc}") from exc
                print(f"serving: optional model '{name}' unavailable ({exc})")
        return cls(relevance_fn=kw["relevance_fn"], relevance_threshold=kw["threshold"],
                   event_type_fn=kw["event_type_fn"], ner_fn=kw["ner_fn"],
                   re_fn=kw.get("re_fn"), evidence_model=kw.get("evidence_model"),
                   known_entities=kw["known_entities"])
