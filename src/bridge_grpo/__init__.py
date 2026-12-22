"""Bridge-GRPO study APIs and the legacy experiment-planning interface."""

__version__ = "0.1.0"

# Delay loading PyTorch until a study API is requested.
__all__ = ["Net", "Potential", "hard_reward", "smooth_reward", "load_base",
           "rollout", "sample_paths", "source", "generator"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from . import core

    value = getattr(core, name)
    globals()[name] = value
    return value
