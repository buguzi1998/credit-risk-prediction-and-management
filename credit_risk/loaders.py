"""Data loading classes.

``DataLoader`` is an abstract base class (abstraction). Concrete loaders only
implement ``_read``; the shared ``load`` method (template method pattern) does
the existence check, error wrapping and logging for all of them
(inheritance, polymorphism).
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Union

import pandas as pd

from .exceptions import DataLoadError

logger = logging.getLogger(__name__)


class DataLoader(ABC):
    """Abstract source of raw borrower data."""

    def __init__(self, path: Union[str, Path]) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        """Location of the file being loaded (read-only)."""
        return self._path

    @abstractmethod
    def _read(self) -> pd.DataFrame:
        """Read the file into a DataFrame. Implemented by subclasses."""

    def load(self) -> pd.DataFrame:
        """Load the data, converting any low-level failure into ``DataLoadError``."""
        if not self._path.exists():
            raise DataLoadError(f"File not found: {self._path}")
        try:
            df = self._read()
        except DataLoadError:
            raise
        except Exception as exc:  # pandas/xlrd raise many different types
            raise DataLoadError(f"Could not read {self._path.name}: {exc}") from exc
        if df.empty:
            raise DataLoadError(f"{self._path.name} contains no rows")
        logger.info("Loaded %d rows x %d columns from %s", *df.shape, self._path.name)
        return df


class CSVLoader(DataLoader):
    """Loads comma-separated files."""

    def _read(self) -> pd.DataFrame:
        return pd.read_csv(self._path)


class ExcelLoader(DataLoader):
    """Loads Excel files. The UCI file keeps its real header on the second row."""

    def __init__(self, path: Union[str, Path], header_row: int = 1) -> None:
        super().__init__(path)
        self._header_row = header_row

    def _read(self) -> pd.DataFrame:
        df = pd.read_excel(self._path, header=self._header_row)
        if "LIMIT_BAL" not in [str(c).strip() for c in df.columns]:
            # Header was on the first row after all (a cleaned export)
            df = pd.read_excel(self._path, header=0)
        return df


class LoaderFactory:
    """Chooses the right ``DataLoader`` subclass from the file extension."""

    _registry = {".csv": CSVLoader, ".xls": ExcelLoader, ".xlsx": ExcelLoader}

    @classmethod
    def create(cls, path: Union[str, Path]) -> DataLoader:
        suffix = Path(path).suffix.lower()
        if suffix not in cls._registry:
            raise DataLoadError(f"Unsupported file type '{suffix}'. Use .csv, .xls or .xlsx")
        return cls._registry[suffix](path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> pd.DataFrame:
        """Convenience: create the right loader and load in one call."""
        return cls.create(path).load()
