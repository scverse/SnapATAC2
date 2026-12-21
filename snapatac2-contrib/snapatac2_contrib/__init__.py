import logging
import sys

from . import metrics
from ._version import __version__  # noqa: F401

logging.basicConfig(
    stream=sys.stderr,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)

del sys, logging

__all__ = ["metrics"]
