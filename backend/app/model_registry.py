"""Lazily create one shared sentence-transformer model per backend process."""

from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def get_sentence_transformer() -> SentenceTransformer:
    return SentenceTransformer("all-MiniLM-L6-v2")
