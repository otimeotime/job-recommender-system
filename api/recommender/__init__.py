"""Choose the recommendation model. The RECOMMENDER setting names it: "mock", or
"package.module:ClassName".
"""
import importlib
from pathlib import Path

from api import config
from api.db import SessionLocal
from api.recommender.base import Filters, NullProgress, Progress, Recommendation, Recommender, RecommendResult

__all__ = ["Filters", "NullProgress", "Progress", "Recommendation", "Recommender", "RecommendResult", "get_recommender", "load_recommender"]


def load_recommender(spec, session_factory=SessionLocal) -> Recommender:
    """Usage: Load a model by name.
    Input: spec (value of RECOMMENDER), session_factory (opens a database session).
    Output: the model; raises ValueError if the name is not valid.
    """
    if spec == "mock":
        from api.recommender.mock import MockRecommender
        return MockRecommender(session_factory)
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"RECOMMENDER must be 'mock' or 'package.module:ClassName', got {spec!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(session_factory)


INDEX_FILE = Path("data/model/tfidf/jobs_meta.parquet")  # changed by the weekly run (collectors/weekly.py)
_loaded = {}  # the model and the index time it was loaded with


def _index_time():
    """Usage: Get when the TF-IDF index last changed. Input: none. Output: seconds, or None if there is none."""
    try:
        return INDEX_FILE.stat().st_mtime
    except OSError:
        return None


def get_recommender() -> Recommender:
    """Usage: Give the model to the web requests. It is loaded once, because loading can be slow, and
    again when the weekly run writes a new index.
    Input: none.
    Output: the model.
    """
    stamp = _index_time()
    if "model" not in _loaded or _loaded["stamp"] != stamp:
        _loaded.update(model=load_recommender(config.RECOMMENDER), stamp=stamp)
    return _loaded["model"]
