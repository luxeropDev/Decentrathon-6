"""Where our kernels enter Soup's training run. Every patch is looked up at call time by the code
it replaces, checks that it sees the training case it was written for, and otherwise calls the
original function."""

import logging

from . import bnb, metrics, qwen2

log = logging.getLogger("solution")


def install():
    """Install every patch once; returns the names of the patched functions."""
    installed = []
    for module in (qwen2, bnb, metrics):
        try:
            installed += module.install()
        except ImportError as exc:  # a library this patch needs is not installed
            log.warning("solution: %s not installed (%s)", module.__name__, exc)
    return installed
