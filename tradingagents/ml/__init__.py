"""Phase 4 meta-labeling (offline train, microsecond live inference)."""

from __future__ import annotations

__all__ = ["MetaModel", "build_dataset", "walk_forward_train", "resolve_model_dir"]


def __getattr__(name: str):
    if name == "MetaModel":
        from tradingagents.ml.model import MetaModel

        return MetaModel
    if name == "build_dataset":
        from tradingagents.ml.dataset import build_dataset

        return build_dataset
    if name == "walk_forward_train":
        from tradingagents.ml.trainer import walk_forward_train

        return walk_forward_train
    if name == "resolve_model_dir":
        from tradingagents.ml.model import resolve_model_dir

        return resolve_model_dir
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
