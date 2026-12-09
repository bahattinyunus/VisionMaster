"""VisionMaster core computer vision package."""

from __future__ import annotations

import importlib
from types import ModuleType

__version__ = "3.0.0"

_SUBMODULES = (
    "camera",
    "utils",
    "preprocessing",
    "filters",
    "detection",
    "segmentation",
    "ai_vision",
    "geometry3d",
    "tracking",
    "metrics",
)

__all__ = ["__version__", *_SUBMODULES]


def __getattr__(name: str) -> ModuleType:
    """Lazily load VisionMaster submodules so ``import src`` never fails in isolation."""
    if name in _SUBMODULES:
        try:
            module = importlib.import_module(f".{name}", __name__)
        except ModuleNotFoundError as exc:
            if exc.name == f"{__name__}.{name}":
                raise AttributeError(
                    f"module {__name__!r} has no attribute {name!r}"
                ) from exc
            raise
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
