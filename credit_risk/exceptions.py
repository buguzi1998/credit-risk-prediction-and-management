"""Custom exception hierarchy for the credit risk tool.

A single base class lets callers (CLI, dashboard) catch every expected,
domain-level failure with one ``except CreditRiskError`` while still being able
to react to specific problems.
"""


class CreditRiskError(Exception):
    """Base class for all errors raised deliberately by this package."""


class ConfigurationError(CreditRiskError):
    """Raised when a setting or threshold has an invalid value."""


class DataLoadError(CreditRiskError):
    """Raised when a data file cannot be found or read."""


class InvalidDataError(CreditRiskError):
    """Raised when data fails structural validation (missing columns, no valid rows)."""


class ModelNotFittedError(CreditRiskError):
    """Raised when a model, preprocessor or pipeline is used before it is trained."""
