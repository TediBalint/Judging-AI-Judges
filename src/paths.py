"""Project-wide paths. Every relative path in a config is resolved against ROOT."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CONFIGS = ROOT / "configs"
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
QUESTION_SETS = PROCESSED / "question_sets"
EXPERIMENTS = ROOT / "experiments"
OUTPUTS = ROOT / "outputs"
DOCS = ROOT / "docs"


def resolve(path):
    """Return an absolute Path; relative paths are taken relative to the project root."""
    if path is None:
        return None
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path
