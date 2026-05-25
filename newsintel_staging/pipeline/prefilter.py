"""Stage A — recall-tuned prefilter (no LLM, no cost).

Three signals, combined with UNION (any positive → keep):

1. **Keyword regex** — broad per-type regexes catch obvious mentions
   (the same regexes that worked well in the stratified-sample dryrun).
2. **Embedding cosine** — sentence-transformers all-MiniLM-L6-v2 encodes
   the article (title + first 500 chars of body) and computes cosine
   similarity to each per-type prototype sentence (10 per type). If any
   cosine ≥ threshold, the signal fires.
3. **Heuristic** — simple length / source rules. Stays minimal; mostly an
   extension point.

This is intentionally recall-tuned. Stage B (LLM Pass-1) is where
precision happens. Goal: ≥98% recall on a labeled set, dropping ~70–80%
of the input volume.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from newsintel_staging.pipeline.prefilter_prototypes import (
    PROTOTYPES,
    all_prototype_sentences,
    prototype_index_to_type,
)

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #


# Multilingual model — shared embedding space for English + Bengali.
# English prototype sentences match Bengali article text cross-lingually.
DEFAULT_EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_COSINE_THRESHOLD: float = 0.60      # English articles
DEFAULT_COSINE_THRESHOLD_BN: float = 0.72   # Bengali — multilingual model less precise cross-lingually
DEFAULT_MIN_WORD_COUNT: int = 50  # heuristic floor; notebook 02 already drops < 50
DEFAULT_BLOB_CHAR_LIMIT: int = 800  # how much of body to embed (faster + cheap)


# --------------------------------------------------------------------------- #
# Keyword regexes — lifted from the stratified-sample dryrun
# --------------------------------------------------------------------------- #


KEYWORD_REGEXES: dict[str, re.Pattern[str]] = {
    "accident": re.compile(
        r"\b(accident|crash(es|ed|ing)?|collision|killed|injured|deaths?|"
        r"casualt|overturn|derail|capsiz|hit-and-run|fatal)\b",
        re.IGNORECASE,
    ),
    "disaster": re.compile(
        r"\b(flood(s|ing|ed|waters)?|cyclone|earthquake|wildfire|landslide|"
        r"tornado|tsunami|blaze|hurricane|monsoon\s+(damage|destruct|devastat))\b",
        re.IGNORECASE,
    ),
    "crop_report": re.compile(
        r"\b(yield|harvest(ed|ing)?|paddy|kharif|boro|aman|jute|"
        r"crop\s+(production|output|yield)|farmers?|hectares?\s+of|sown|cultivation|"
        r"agricultur(e|al))\b",
        re.IGNORECASE,
    ),
    "crime": re.compile(
        r"\b(murder(ed|er|ers)?|rape(d|s|ist)?|raping|"
        r"robber(y|s)?|robbed|burglar(y|ies)?|kidnap(ped|ping)?|"
        r"assault(ed|s)?|arrest(ed|s)?|charged\s+with|sentenced|convict(ed)?|"
        r"drug\s+bust|police\s+(detain|raid|seiz|nab))\b",
        re.IGNORECASE,
    ),
}

# Bengali keyword regexes — compound event-specific phrases only.
#
# WHY COMPOUND: single words like নিহত (killed), আহত (injured), গ্রেপ্তার
# (arrested) appear in ~80% of Bengali news (political protests, COVID tallies,
# sports injuries, financial collapses, etc.).  Requiring a *compound* phrase
# ties the word to an event-specific context, reducing false positives from
# ~73% pass rate to a tighter band.
#
# Each pattern requires EITHER a specific event noun OR a contextual phrase
# that makes the event type unambiguous.
KEYWORD_REGEXES_BN: dict[str, re.Pattern[str]] = {
    # Road/rail/water accident + fatality/injury word in close proximity.
    # দুর্ঘটনা=accident, সড়ক=road, রেল=rail, নৌকাডুবি=boat-sink, লঞ্চডুবি=launch-sink
    "accident": re.compile(
        r"সড়ক দুর্ঘটনা|রেল দুর্ঘটনা|নৌকাডুবি|লঞ্চডুবি|ফেরিডুবি|"
        r"দুর্ঘটনায় নিহত|দুর্ঘটনায় আহত|"
        r"বাস.{0,12}খাদে|ট্রাক.{0,12}সংঘর্ষ|ট্রেন.{0,12}দুর্ঘটনা|"
        r"মাইক্রোবাস.{0,15}উল্টে|সেতু থেকে পড়ে নিহত|ট্রলার.{0,12}ডুবে"
    ),
    # Named disaster types OR disaster-word + damage/death phrase.
    # অগ্নিকাণ্ড=fire incident (specific compound), জলোচ্ছ্বাস=tidal surge
    "disaster": re.compile(
        r"ঘূর্ণিঝড়|ভূমিকম্প|অগ্নিকাণ্ড|ভূমিধস|জলোচ্ছ্বাস|"
        r"বন্যায়.{0,20}(ক্ষতি|নিহত|ডুবে|ভেসে)|"
        r"বজ্রপাতে নিহত|ঝড়ে.{0,15}(ক্ষতি|নিহত|ভেঙে পড়)|"
        r"আগুনে.{0,15}(পুড়ে|ভস্ম|ক্ষতি|নিহত)"
    ),
    # Specific crop + season/operation words; avoid bare ধান/ফসল which appear
    # in economic/trade/market articles.
    "crop_report": re.compile(
        r"বোরো ধান|আমন ধান|আউশ ধান|ফসল উৎপাদন|ফলন লক্ষ্যমাত্রা|"
        r"কৃষি সম্প্রসারণ অধিদপ্তর|বীজ বপন|ধান কাটা|ফসল ঘরে তোলা|"
        r"হেক্টর জমিতে.{0,10}চাষ|কৃষকদের.{0,15}(ক্ষতি|ক্ষতিপূরণ|সহায়তা)"
    ),
    # Crime requires a law-enforcement or legal frame — not just a death word.
    # র‌্যাব=RAB (elite police), হত্যা মামলা=murder case (legal frame)
    "crime": re.compile(
        r"হত্যা মামলা|ধর্ষণ মামলা|ডাকাতি.{0,15}(সংঘটিত|মামলা)|"
        r"পুলিশ.{0,20}গ্রেপ্তার|র‌্যাব.{0,20}অভিযান|"
        r"অপহরণ করে.{0,20}(মুক্তিপণ|হত্যা)|"
        r"মাদক.{0,15}(মামলা|আটক|উদ্ধার)|"
        r"আসামি.{0,15}(গ্রেপ্তার|পলাতক)|ছিনতাইকারী"
    ),
}


# --------------------------------------------------------------------------- #
# Decision + Report dataclasses
# --------------------------------------------------------------------------- #


@dataclass(slots=True, frozen=True)
class PrefilterDecision:
    """Per-article output of the prefilter."""

    article_id: str
    kept: bool
    keyword_hits: tuple[str, ...]
    embedding_hits: tuple[str, ...]  # types where any prototype crossed threshold
    embedding_top_type: str | None
    embedding_top_score: float
    heuristic_kept: bool
    drop_reason: str | None  # set only when kept=False

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True, frozen=True)
class PrefilterReport:
    input_rows: int
    kept_rows: int
    dropped_rows: int
    kept_by_keyword: int
    kept_by_embedding: int
    kept_by_heuristic: int
    kept_by_any: int                          # union — what actually got through
    drop_reasons: dict[str, int] = field(default_factory=dict)
    per_type_keyword_hits: dict[str, int] = field(default_factory=dict)
    per_type_embedding_hits: dict[str, int] = field(default_factory=dict)
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD
    cosine_threshold_bn: float = DEFAULT_COSINE_THRESHOLD_BN
    kept_by_keyword_only: int = 0   # keyword fired, embedding did not
    kept_by_embedding_only: int = 0  # embedding fired, keyword did not

    def to_jsonable(self) -> dict[str, Any]:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Embedding helper — cached + lazy
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def _get_encoder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Lazy-load the sentence-transformer (cached across calls)."""
    from sentence_transformers import SentenceTransformer
    logger.info("Loading sentence-transformer: %s", model_name)
    return SentenceTransformer(model_name, device="cpu")


@lru_cache(maxsize=1)
def _get_prototype_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> np.ndarray:
    """Encode + cache the prototype sentences (one-time work)."""
    encoder = _get_encoder(model_name)
    protos = all_prototype_sentences()
    return encoder.encode(protos, normalize_embeddings=True, show_progress_bar=False)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def make_blob(*, title: str | None, body: str | None,
              char_limit: int = DEFAULT_BLOB_CHAR_LIMIT) -> str:
    """The text we feed to keyword + embedding signals."""
    title = (title or "").strip()
    body = (body or "").strip()[:char_limit]
    return f"{title}\n{body}".strip()


def signal_keyword(text: str) -> tuple[str, ...]:
    """Return tuple of event_types whose regex matched anywhere in ``text``.

    Checks English and Bengali regexes in one pass — English text won't
    trigger Bengali patterns and vice versa, so running both is safe.
    """
    if not text:
        return ()
    hits: set[str] = set()
    for t, pat in KEYWORD_REGEXES.items():
        if pat.search(text):
            hits.add(t)
    for t, pat in KEYWORD_REGEXES_BN.items():
        if pat.search(text):
            hits.add(t)
    return tuple(sorted(hits))


def signal_embedding(
    text: str,
    proto_embs: np.ndarray,
    threshold: float = DEFAULT_COSINE_THRESHOLD,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> tuple[tuple[str, ...], str | None, float]:
    """Return (hit_types, top_type, top_score) for an article text.

    A type is a "hit" if AT LEAST ONE of its prototypes exceeds threshold.
    """
    if not text.strip():
        return (), None, 0.0
    encoder = _get_encoder(model_name)
    art_emb = encoder.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]
    # cosine = dot product when both vectors are unit-normalized
    sims = proto_embs @ art_emb
    top_idx = int(np.argmax(sims))
    top_score = float(sims[top_idx])
    top_type = prototype_index_to_type(top_idx)

    hits: set[str] = set()
    for i, s in enumerate(sims):
        if s >= threshold:
            hits.add(prototype_index_to_type(i))
    return tuple(sorted(hits)), top_type, top_score


def signal_heuristic(
    *,
    word_count: int | None,
    source: str | None = None,
    min_word_count: int = DEFAULT_MIN_WORD_COUNT,
) -> bool:
    """Cheap source/length checks. True means 'keep' from a heuristic perspective.

    Currently: just enforces a word-count floor. Source-based exclusion is
    intentionally left disabled — adding it changes recall, requires labels
    to tune. Extension point for the future.
    """
    if word_count is None:
        return True
    return int(word_count) >= min_word_count


def _embedding_cache_key(
    article_ids: list[str],
    model_name: str,
    blob_char_limit: int,
) -> str:
    """12-char hex key that uniquely identifies a (articles, model, limit) combo."""
    import hashlib
    payload = model_name + str(blob_char_limit) + "".join(sorted(article_ids))
    return hashlib.md5(payload.encode()).hexdigest()[:12]


def prefilter_articles(
    articles_df: pd.DataFrame,
    *,
    cosine_threshold: float = DEFAULT_COSINE_THRESHOLD,
    cosine_threshold_bn: float = DEFAULT_COSINE_THRESHOLD_BN,
    min_word_count: int = DEFAULT_MIN_WORD_COUNT,
    blob_char_limit: int = DEFAULT_BLOB_CHAR_LIMIT,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    progress_every: int = 500,
    embedding_cache_dir: Path | None = None,
) -> tuple[pd.DataFrame, list[PrefilterDecision], PrefilterReport]:
    """Apply the 3-signal union prefilter to every article.

    Parameters
    ----------
    articles_df:
        Cleaned-articles parquet (``s02_cleaned_articles``). Required columns:
        ``article_id, title, body, word_count, source``.
    cosine_threshold:
        Min cosine for the embedding signal on English articles.
    cosine_threshold_bn:
        Min cosine for Bengali articles — higher because the multilingual model
        is less precise cross-lingually and more Bengali articles land in a
        similar embedding neighbourhood.
    min_word_count:
        Heuristic word-count floor.
    blob_char_limit:
        How many chars of ``body`` to include in the keyword + embedding blob.
        Smaller is faster; too small loses recall.
    progress_every:
        Log a progress line every N articles.
    embedding_cache_dir:
        Directory to store/load cached article embeddings. Cache filename is
        ``emb_<model>_<hash>.npy`` — automatically invalidated when the article
        set, model, or blob_char_limit changes. Pass ``paths.staging`` from
        _shared.py for a sensible default location.

    Returns
    -------
    (filtered_df, decisions, report)
        ``filtered_df`` is ``articles_df`` restricted to kept rows.
        ``decisions`` is one ``PrefilterDecision`` per input row (kept or not).
    """
    required = {"article_id", "title", "body", "word_count"}
    missing = required - set(articles_df.columns)
    if missing:
        raise ValueError(
            f"articles_df missing required columns: {sorted(missing)}; "
            f"got {sorted(articles_df.columns)}"
        )

    # Pre-encode prototypes once (cached).
    proto_embs = _get_prototype_embeddings(model_name)

    decisions: list[PrefilterDecision] = []
    kept_ids: list[str] = []
    counts = {
        "kept_by_keyword": 0,
        "kept_by_embedding": 0,
        "kept_by_heuristic": 0,
        "kept_by_any": 0,
        "kept_by_keyword_only": 0,
        "kept_by_embedding_only": 0,
    }
    per_type_kw: dict[str, int] = {t: 0 for t in PROTOTYPES}
    per_type_emb: dict[str, int] = {t: 0 for t in PROTOTYPES}
    drop_reasons: dict[str, int] = {}

    # Build encoder once via the helper (don't pass model_name on each call).
    encoder = _get_encoder(model_name)

    # Build blobs (title + truncated body) for every article.
    blobs: list[str] = []
    for r in articles_df.itertuples(index=False):
        blobs.append(make_blob(title=r.title, body=r.body, char_limit=blob_char_limit))
    n = len(blobs)

    # ── Embedding cache ───────────────────────────────────────────────────────
    # Cache key encodes (model, article ids, blob_char_limit) so stale files
    # are never accidentally reused after the article set or config changes.
    cache_file: Path | None = None
    if embedding_cache_dir is not None:
        embedding_cache_dir.mkdir(parents=True, exist_ok=True)
        model_slug = model_name.split("/")[-1]
        cache_key = _embedding_cache_key(
            list(articles_df["article_id"]), model_name, blob_char_limit
        )
        cache_file = embedding_cache_dir / f"emb_{model_slug}_{cache_key}.npy"

    if cache_file is not None and cache_file.exists():
        logger.info("Loading article embeddings from cache: %s", cache_file.name)
        article_embs = np.load(cache_file)
        if article_embs.shape[0] != len(blobs):
            logger.warning(
                "Cache row count mismatch (%d vs %d) — re-encoding.",
                article_embs.shape[0], len(blobs),
            )
            cache_file = None  # fall through to encode
        else:
            logger.info("  loaded %s embeddings from cache.", article_embs.shape)

    if cache_file is None or not cache_file.exists():
        BATCH = 64
        all_embs: list[np.ndarray] = []
        logger.info("Encoding %d article blobs ...", n)
        for start in range(0, n, BATCH):
            chunk = blobs[start:start + BATCH]
            embs = encoder.encode(
                chunk, normalize_embeddings=True, show_progress_bar=False,
                batch_size=BATCH,
            )
            all_embs.append(embs)
            if (start // BATCH) % 10 == 0 and start > 0:
                logger.info("  encoded %d / %d", start + len(chunk), n)
        article_embs = np.vstack(all_embs) if all_embs else np.zeros((0, proto_embs.shape[1]))
        if cache_file is not None:
            np.save(cache_file, article_embs)
            logger.info("Saved article embeddings to cache: %s", cache_file.name)

    # All-pairs cosine: (n_articles, n_prototypes)
    sims_matrix = article_embs @ proto_embs.T

    # Build a fast language lookup (handles missing 'language' column gracefully)
    languages: list[str] = (
        list(articles_df["language"].fillna("en"))
        if "language" in articles_df.columns
        else ["en"] * len(articles_df)
    )

    for i, r in enumerate(articles_df.itertuples(index=False)):
        blob = blobs[i]
        lang = languages[i]

        # 1. Keyword signal
        kw_hits = signal_keyword(blob)

        # 2. Embedding signal — per-language cosine threshold
        sims = sims_matrix[i]
        top_idx = int(np.argmax(sims))
        top_score = float(sims[top_idx])
        top_type = prototype_index_to_type(top_idx)
        _threshold = cosine_threshold_bn if lang == "bn" else cosine_threshold
        emb_hits: set[str] = set()
        for j, s in enumerate(sims):
            if s >= _threshold:
                emb_hits.add(prototype_index_to_type(j))
        emb_hits_t = tuple(sorted(emb_hits))

        # 3. Heuristic
        h_kept = signal_heuristic(
            word_count=getattr(r, "word_count", None),
            source=getattr(r, "source", None),
            min_word_count=min_word_count,
        )

        kept = bool(kw_hits) or bool(emb_hits_t) or False  # heuristic alone doesn't keep
        # ... but heuristic CAN drop: a too-short article never keeps.
        if not h_kept:
            kept = False

        if kept:
            kept_ids.append(r.article_id)
            counts["kept_by_any"] += 1
            if kw_hits:    counts["kept_by_keyword"] += 1
            if emb_hits_t: counts["kept_by_embedding"] += 1
            if h_kept:     counts["kept_by_heuristic"] += 1
            if kw_hits and not emb_hits_t:  counts["kept_by_keyword_only"] += 1
            if emb_hits_t and not kw_hits:  counts["kept_by_embedding_only"] += 1
            for t in kw_hits:
                per_type_kw[t] += 1
            for t in emb_hits_t:
                per_type_emb[t] += 1
            drop_reason: str | None = None
        else:
            if not h_kept:
                drop_reason = "heuristic_below_min_word_count"
            elif not kw_hits and not emb_hits_t:
                drop_reason = "no_signal_fired"
            else:
                drop_reason = "unknown"
            drop_reasons[drop_reason] = drop_reasons.get(drop_reason, 0) + 1

        decisions.append(PrefilterDecision(
            article_id=r.article_id,
            kept=kept,
            keyword_hits=kw_hits,
            embedding_hits=emb_hits_t,
            embedding_top_type=top_type,
            embedding_top_score=top_score,
            heuristic_kept=h_kept,
            drop_reason=drop_reason,
        ))

        if progress_every > 0 and (i + 1) % progress_every == 0:
            logger.info("  decided %d / %d  (kept so far: %d)", i + 1, n, counts["kept_by_any"])

    filtered_df = articles_df[articles_df["article_id"].isin(set(kept_ids))].reset_index(drop=True)

    report = PrefilterReport(
        input_rows=len(articles_df),
        kept_rows=len(filtered_df),
        dropped_rows=len(articles_df) - len(filtered_df),
        kept_by_keyword=counts["kept_by_keyword"],
        kept_by_embedding=counts["kept_by_embedding"],
        kept_by_heuristic=counts["kept_by_heuristic"],
        kept_by_any=counts["kept_by_any"],
        kept_by_keyword_only=counts["kept_by_keyword_only"],
        kept_by_embedding_only=counts["kept_by_embedding_only"],
        drop_reasons=drop_reasons,
        per_type_keyword_hits=per_type_kw,
        per_type_embedding_hits=per_type_emb,
        cosine_threshold=cosine_threshold,
        cosine_threshold_bn=cosine_threshold_bn,
    )
    logger.info(
        "prefilter: %d → %d kept  (%.1f%% drop)  "
        "[keyword=%d, embedding=%d, both/any=%d]",
        report.input_rows, report.kept_rows,
        100 * report.dropped_rows / report.input_rows if report.input_rows else 0,
        report.kept_by_keyword, report.kept_by_embedding, report.kept_by_any,
    )
    return filtered_df, decisions, report


def write_prefilter_outputs(
    decisions: list[PrefilterDecision],
    report: PrefilterReport,
    *,
    decisions_path: Path,
    report_path: Path,
) -> None:
    """Persist decisions parquet + report JSON."""
    decisions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([d.to_jsonable() for d in decisions])
    df.to_parquet(decisions_path, engine="pyarrow", compression="snappy", index=False)
    import json
    report_path.write_text(json.dumps(report.to_jsonable(), indent=2) + "\n")
    logger.info("Wrote %d decisions to %s + report to %s", len(df), decisions_path, report_path)


# --------------------------------------------------------------------------- #
# Recall measurement against a labeled set
# --------------------------------------------------------------------------- #


def measure_recall_against_labels(
    decisions: list[PrefilterDecision],
    labels_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute recall of the prefilter against a label set.

    Parameters
    ----------
    decisions:
        Output of ``prefilter_articles``.
    labels_df:
        Output of notebook 03 — must have ``article_id`` and ``no_event`` cols.
        Articles where ``no_event=False`` are the "true positives" we must
        not drop.

    Returns
    -------
    Dict with keys: ``positives``, ``true_positives_kept``, ``recall``,
    ``negatives``, ``negatives_dropped``, ``specificity``.
    """
    dec_kept = {d.article_id for d in decisions if d.kept}
    pos_ids = set(labels_df[~labels_df["no_event"].astype(bool)]["article_id"])
    neg_ids = set(labels_df[labels_df["no_event"].astype(bool)]["article_id"])
    tp = pos_ids & dec_kept
    tn = neg_ids - dec_kept
    return {
        "positives": len(pos_ids),
        "true_positives_kept": len(tp),
        "recall": round(len(tp) / len(pos_ids), 4) if pos_ids else None,
        "missed_positives": sorted(pos_ids - dec_kept),
        "negatives": len(neg_ids),
        "negatives_dropped": len(tn),
        "specificity": round(len(tn) / len(neg_ids), 4) if neg_ids else None,
    }
