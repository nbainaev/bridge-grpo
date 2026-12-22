"""Terminal rewards of the preprint and their smooth surrogate."""


__all__ = ["binary_terminal_reward", "privileged_smooth_reward"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from .. import core

    return core.hard_reward if name == "binary_terminal_reward" else core.smooth_reward
