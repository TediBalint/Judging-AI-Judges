"""Small helpers shared by scripts and notebooks."""

import re
from pathlib import Path

from src.paths import OUTPUTS, resolve


def ensure_parent(path):
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _byte_level_table():
    """Inverse of GPT-2's bytes_to_unicode: the printable character used for each byte in byte-level BPE vocabularies."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_BYTE_DECODER = _byte_level_table()


def fix_byte_level(text):
    """Undo raw byte-level BPE symbols ("Ġword", "Ċ") that some tokenizer/transformers combinations return from
    decode (seen with DeepSeek-R1-0528-Qwen3-8B under transformers 5). Text without such symbols is unchanged."""
    if "Ġ" not in text and "Ċ" not in text:
        return text
    out = bytearray()
    for ch in text:
        if ch in _BYTE_DECODER:
            out.append(_BYTE_DECODER[ch])
        else:
            out.extend(ch.encode("utf-8"))
    return out.decode("utf-8", errors="replace")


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
