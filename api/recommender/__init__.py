"""Choose the recommendation model. The RECOMMENDER setting names it: "mock", or
"package.module:ClassName".
"""
import importlib
from functools import lru_cache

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


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    """Usage: Give the model to the web requests. It is loaded once, because loading can be slow.
    Input: none.
    Output: the model.
    """
    return load_recommender(config.RECOMMENDER)
