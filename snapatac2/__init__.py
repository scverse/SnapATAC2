from importlib.metadata import version
from sys import stderr

from snapatac2._snapatac2 import (
    AnnData,
    AnnDataSet,
    PyDNAMotif,
    PyDNAMotifScanner,
    PyDNAMotifTest,
    concat,
    get_write_options,
    read,
    read_dataset,
    read_motifs,
    read_mtx,
    set_write_options,
)

from . import datasets, genome, metrics
from . import export as ex
from . import plotting as pl
from . import preprocessing as pp
from . import tools as tl
from ._io import read_10x_mtx

__version__ = version("snapatac2")

__all__ = [
    "AnnData",
    "AnnDataSet",
    "PyDNAMotif",
    "PyDNAMotifScanner",
    "PyDNAMotifTest",
    "concat",
    "datasets",
    "ex",
    "genome",
    "get_write_options",
    "metrics",
    "pl",
    "pp",
    "read",
    "read_10x_mtx",
    "read_dataset",
    "read_motifs",
    "read_mtx",
    "set_write_options",
    "tl",
]

import logging

logging.basicConfig(
    stream=stderr,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
)
