"""
Text feature extraction for the NewsIntel ML classifiers.

Supports:
  - TF-IDF (character + word n-grams, sublinear_tf)
  - Optional sentence-transformer embeddings (MiniLM)

TF-IDF is the default for Phase 1 (fast, CPU-only, strong baseline).
Embeddings are available as an optional layer.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

logger = logging.getLogger(__name__)

# Type alias accepted by sklearn fit/transform
TextData = list[str]


# ──────────────────────────────────────────────────────────────────────────────
# Feature builder
# ──────────────────────────────────────────────────────────────────────────────

class TextFeatureExtractor:
    """
    Fit / transform text to a feature matrix suitable for sklearn classifiers.

    Parameters
    ----------
    max_features   : Vocabulary cap for TF-IDF.
    ngram_range    : (min_n, max_n) for word n-grams.
    char_ngrams    : Whether to include character-level n-grams.
    sublinear_tf   : Apply log(1 + tf) scaling (recommended).
    use_embeddings : Whether to also include MiniLM sentence embeddings
                     (requires sentence-transformers installed).
    embedding_model: Model name for sentence-transformers.
    """

    DEFAULT_WORD_NGRAMS = (1, 2)
    DEFAULT_CHAR_NGRAMS = (3, 5)

    def __init__(
        self,
        max_features: int = 50_000,
        ngram_range: tuple[int, int] = (1, 2),
        char_ngrams: bool = True,
        sublinear_tf: bool = True,
        use_embeddings: bool = False,
        embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        min_df: int = 2,
    ) -> None:
        self.max_features    = max_features
        self.ngram_range     = ngram_range
        self.char_ngrams     = char_ngrams
        self.sublinear_tf    = sublinear_tf
        self.use_embeddings  = use_embeddings
        self.embedding_model = embedding_model
        self.min_df          = min_df

        self._vectorizer: Optional[Pipeline] = None
        self._emb_model  = None

    # ── sklearn-compatible methods ────────────────────────────────────────────

    def fit(self, texts: TextData) -> "TextFeatureExtractor":
        self._vectorizer = self._build_pipeline()
        self._vectorizer.fit(texts)
        logger.info(
            "TF-IDF fitted on %d samples  vocab=%s",
            len(texts),
            getattr(self._vectorizer, "vocabulary_", "?"),
        )
        if self.use_embeddings:
            self._fit_embedder()
        return self

    def transform(self, texts: TextData):
        """
        Returns a scipy sparse matrix (default) or dense ndarray (only if use_embeddings=True).
        Callers should never call .toarray() — sklearn classifiers handle sparse natively.
        """
        if self._vectorizer is None:
            raise RuntimeError("Call fit() before transform().")
        tfidf_mat = self._vectorizer.transform(texts)

        if not self.use_embeddings or self._emb_model is None:
            return tfidf_mat   # keep sparse — huge memory saving

        # Embeddings require dense; only branch taken when explicitly enabled
        from scipy.sparse import hstack as sp_hstack
        embs = self._emb_model.encode(
            texts, batch_size=256, show_progress_bar=False, convert_to_numpy=True
        )
        from scipy.sparse import csr_matrix
        return sp_hstack([tfidf_mat, csr_matrix(embs)])

    def fit_transform(self, texts: TextData) -> np.ndarray:
        return self.fit(texts).transform(texts)

    # ── persistence ───────────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "vectorizer": self._vectorizer,
            "config": {
                "max_features": self.max_features,
                "ngram_range": self.ngram_range,
                "char_ngrams": self.char_ngrams,
                "sublinear_tf": self.sublinear_tf,
                "use_embeddings": self.use_embeddings,
                "embedding_model": self.embedding_model,
                "min_df": self.min_df,
            },
        }
        joblib.dump(state, path)
        logger.info("Vectorizer saved to %s", path)

    @classmethod
    def load(cls, path: Path | str) -> "TextFeatureExtractor":
        state = joblib.load(path)
        cfg = state["config"]
        obj = cls(**cfg)
        obj._vectorizer = state["vectorizer"]
        if cfg.get("use_embeddings"):
            obj._fit_embedder()
        logger.info("Vectorizer loaded from %s", path)
        return obj

    # ── internal helpers ──────────────────────────────────────────────────────

    def _build_pipeline(self) -> FeatureUnion:
        """Build TF-IDF feature union (word + optional char n-grams)."""
        word_tfidf = TfidfVectorizer(
            analyzer="word",
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            sublinear_tf=self.sublinear_tf,
            min_df=self.min_df,
            strip_accents="unicode",
        )
        if not self.char_ngrams:
            return word_tfidf  # type: ignore[return-value]

        char_tfidf = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=self.DEFAULT_CHAR_NGRAMS,
            max_features=self.max_features // 2,
            sublinear_tf=self.sublinear_tf,
            min_df=self.min_df,
        )
        return FeatureUnion([("word", word_tfidf), ("char", char_tfidf)])

    def _fit_embedder(self) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            self._emb_model = SentenceTransformer(self.embedding_model)
            logger.info("Sentence-transformer loaded: %s", self.embedding_model)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed — skipping embeddings. "
                "pip install sentence-transformers"
            )
            self._emb_model = None
