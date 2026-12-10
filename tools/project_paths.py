"""Resolve project paths independently of the caller's working directory."""
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(value: str | Path) -> Path:
    """Resolve relative paths from the repository root; keep absolute paths absolute."""
    path = Path(value)
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()
