"""One place to configure logging for the CLI and the dashboard."""
import logging


def setup_logging(level: int = logging.INFO) -> None:
    """Configure console logging once (safe to call repeatedly)."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    root.setLevel(level)
