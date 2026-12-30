"""Renamed keyword arguments: the old name as a deprecated alias."""

from __future__ import annotations

import functools
import inspect
import warnings


def renamed_argument(old: str, new: str = "refine"):
    """Decorator: the keyword ``old`` still works as ``new``, with a
    DeprecationWarning. Positional calls and the signature (``new``) are
    those of the function; giving both names raises TypeError."""
    def decorate(function):
        names = list(inspect.signature(function).parameters)
        position = names.index(new)

        @functools.wraps(function)
        def wrapper(*args, **kwargs):
            if old in kwargs:
                if new in kwargs or len(args) > position:
                    raise TypeError(f"{function.__name__}() got both {new!r} and its deprecated "
                                    f"name {old!r}")
                warnings.warn(f"{function.__name__}({old}=) is deprecated; use {new}=",
                              DeprecationWarning, stacklevel=2)
                kwargs[new] = kwargs.pop(old)
            return function(*args, **kwargs)
        return wrapper
    return decorate
