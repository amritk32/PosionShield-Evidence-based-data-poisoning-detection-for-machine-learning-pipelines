"""Domain exceptions shared by backend modules."""


class DatasetNotFoundError(Exception):
    """Raised when a requested dataset does not exist."""


class InvalidDatasetError(Exception):
    """Raised when a dataset is invalid."""


class AnalyticsError(Exception):
    """Raised when analytics cannot be completed."""


class ModuleSkipped(Exception):
    """Raised when an analytics module cannot run for the current input."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)
