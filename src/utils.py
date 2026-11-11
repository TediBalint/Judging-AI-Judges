"""Small helpers shared by scripts and notebooks."""

import re
from pathlib import Path

from src.paths import OUTPUTS, resolve


def ensure_parent(path):
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_solution_md(solution, file_name, base_dir=OUTPUTS / "solutions"):
    """Write a Markdown rendering for manual inspection, by default under outputs/solutions/."""
    path = Path(base_dir) / file_name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(solution)
    return path


def load_categories(path="docs/categories/cat.md"):
    """Parse a nested Markdown category list (`- Main:` followed by indented `- sub` items)."""
    categories = {}
    with open(resolve(path), encoding="utf-8") as f:
        content = f.read().lower()

    current_category = None
    for line in content.splitlines():
        main_match = re.match(r"^\s*-\s+([^:]+):\s*$", line)
        if main_match:
            current_category = main_match.group(1).strip()
            categories[current_category] = []
            continue
        sub_match = re.match(r"^\s+-\s+([a-zA-Z0-9_]+)\s*$", line)
        if sub_match and current_category:
            categories[current_category].append(sub_match.group(1))
    return categories
