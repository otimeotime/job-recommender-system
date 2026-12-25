"""Pick the recommender named by the RECOMMENDER setting ("mock" or "package.module:ClassName")."""
import importlib
from functools import lru_cache

from api import config
from api.db import SessionLocal
from api.recommender.base import Filters, NullProgress, Progress, Recommendation, Recommender, RecommendResult

__all__ = ["Filters", "NullProgress", "Progress", "Recommendation", "Recommender", "RecommendResult", "get_recommender", "load_recommender"]


def load_recommender(spec, session_factory=SessionLocal) -> Recommender:
    if spec == "mock":
        from api.recommender.mock import MockRecommender
        return MockRecommender(session_factory)
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"RECOMMENDER must be 'mock' or 'package.module:ClassName', got {spec!r}")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(session_factory)


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    """FastAPI dependency. Built once, because a real model is slow to load."""
    return load_recommender(config.RECOMMENDER)
