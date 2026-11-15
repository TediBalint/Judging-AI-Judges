"""Splitting solutions into steps.

`split_solution_into_parts` is the current, lossless splitter: the parts are consecutive slices of the input, so
`join_solution_parts(split_solution_into_parts(text)) == text`. `split_solution_into_parts_legacy` is the old
splitter that produced data/processed/steps.csv (kept unchanged for reproducibility).
"""

import re

# --- current splitter --------------------------------------------------------------------------------------------

# Boundary levels: a solution is cut at every HARD and SENTENCE boundary; a block (between HARD boundaries) longer
# than `max_len` is also cut at its BULLET boundaries.
SENTENCE, BULLET, HARD = 1, 2, 3

# Display math (\[...\], $$...$$) and inline math (\(...\), $...$). Neither may span a blank line, so an
# unclosed delimiter does not swallow the rest of the solution. No cuts inside math.
_DISPLAY_MATH = re.compile(r"\\\[(?:(?!\n[ \t]*\n).)*?\\\]|\$\$(?:(?!\n[ \t]*\n).)*?\$\$", re.DOTALL)
_INLINE_MATH = re.compile(r"\\\((?:(?!\n\s*\n).)*?\\\)|(?<![\\$])\$(?!\$)[^$\n]+?(?<!\\)\$", re.DOTALL)
# Start of a numbered block: "1. ", "2) ", "**3. Title**", "### 4. ", "Step 5:", "**Step 6.**" at a line start.
_NUMBERED = re.compile(
    r"^[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?[ \t]*(?:(?:step|case|part)[ \t]+\d+[ \t]*[:.)]|\d{1,2}[.)](?=[ \t*_]))",
    re.IGNORECASE | re.MULTILINE,
)
_BULLET = re.compile(r"^[ \t]*[-*+•][ \t]+(?=\S)", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n[ \t]*\n\s*")
# Sentence end: . ! ? (optionally followed by closing ** / quotes / brackets) followed by whitespace or end of text.
_SENTENCE_END = re.compile(r"[.!?](?:\*\*|__|[\"')\]])*(?=\s|$)")
_ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "cf.", "fig.", "eq.", "approx.", "resp.", "no.")
_THINK_END = "</think>"


def _skip_ws(text, pos):
    """Move a boundary past following whitespace, so whitespace stays at the end of the previous part."""
    while pos < len(text) and text[pos].isspace():
        pos += 1
    return pos


def _boundaries(text, start):
    """{position: level} of candidate cut positions in text[start:], and the display-math spans."""
    display = [m.span() for m in _DISPLAY_MATH.finditer(text, start)]
    protected = display + [m.span() for m in _INLINE_MATH.finditer(text, start)]

    def inside_math(pos):
        return any(a < pos < b for a, b in protected)

    cuts = {}

    def add(pos, level):
        pos = _skip_ws(text, pos)
        if start < pos < len(text) and not inside_math(pos):
            cuts[pos] = max(cuts.get(pos, 0), level)

    for a, b in display:  # display math is its own unit; cut before and after it
        cuts[a] = HARD if a > start else cuts.get(a, 0)
        add(b, HARD)
    for m in _BLANK_LINE.finditer(text, start):
        add(m.end(), HARD)
    for m in _NUMBERED.finditer(text, start):
        add(m.start(), HARD)
    for m in _BULLET.finditer(text, start):
        add(m.start(), BULLET)
    for m in _SENTENCE_END.finditer(text, start):
        dot = m.start()
        line_start = text.rfind("\n", 0, dot) + 1
        if text[line_start:dot].strip().lstrip("#*_ ").isdigit():  # list marker "3." is not a sentence end
            continue
        word = text[max(start, text.rfind(" ", 0, dot) + 1, line_start):dot + 1].lower()
        if word.endswith(_ABBREVIATIONS):
            continue
        add(m.end(), SENTENCE)
    cuts.pop(start, None)
    return cuts, display


def _length(part):
    return len(part.strip())


def split_solution_into_parts(text, min_length=20, max_len=500, lead_in_max=100):
    """Split a solution into steps, losslessly: `"".join(parts) == text`.

    - Everything up to and including the last `</think>` (the leftover answer header) is the first part.
    - The rest is cut into blocks at hard boundaries: blank lines (paragraphs), the start of every numbered block
      ("1. ...", "**Step 2:**", "### 3. ..."), and before/after every display-math block (\\[...\\], $$...$$).
    - A display-math block keeps the sentence right before it when that sentence is at most `lead_in_max`
      characters ("Rearranging this equation, we get: \\[...\\]"); a longer lead-in becomes its own part.
    - A short part ending in ':' (at most `lead_in_max` characters, e.g. "After testing values of n:") is joined
      to the next part.
    - Every block is also cut at its sentence ends ('.', '!', '?' followed by whitespace; not decimals, list
      markers or "e.g."), and a block longer than `max_len` characters also at its bullet lines.
    - A part with fewer than `min_length` non-whitespace characters is not cut off: a short sentence is joined to
      the text after it (same block), a short part at the end of a block to the part before it. Exception: a
      display-math block whose (too long) lead-in ends with ':' stays on its own.
    Cuts never fall inside math (\\(...\\), $...$, \\[...\\], $$...$$). Whitespace after a cut stays at the end of
    the previous part, so every part but the first starts with content.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text:
        return []

    head_end = text.rfind(_THINK_END)
    head_end = _skip_ws(text, head_end + len(_THINK_END)) if head_end >= 0 else 0

    if head_end == len(text):
        return [text]
    cuts, display = _boundaries(text, head_end)
    positions = [head_end] + sorted(cuts) + [len(text)]
    # atoms: (start, end, level of the boundary at start)
    atoms = [(a, b, cuts.get(a, HARD)) for a, b in zip(positions, positions[1:]) if b > a]

    # Display math: glue a short lead-in sentence to it; the lead-in then starts a new block.
    display_starts = {a for a, _ in display}
    for j in range(1, len(atoms)):
        a, b, level = atoms[j]
        pa, pb, plevel = atoms[j - 1]
        if a in display_starts and pb == a and _length(text[pa:pb]) <= lead_in_max and pa not in display_starts:
            atoms[j - 1] = (pa, pb, HARD)
            atoms[j] = (a, b, 0)  # 0 = never cut here

    # Group: hard blocks; bullets inside blocks that are too long; then sentences.
    def group(items, level):
        groups, current = [], []
        for item in items:
            if current and item[2] >= level:
                groups.append(current)
                current = []
            current.append(item)
        if current:
            groups.append(current)
        return groups

    def span_len(items):
        return _length(text[items[0][0]:items[-1][1]])

    pieces = []
    for block in group(atoms, HARD):
        subs = [block] if span_len(block) <= max_len else group(block, BULLET)
        for sub in subs:
            pieces.extend(group(sub, SENTENCE))

    parts = [text[p[0][0]:p[-1][1]] for p in pieces]
    # does the next part continue the same block (i.e. not after a HARD boundary)?
    continues = [pieces[k + 1][0][2] < HARD for k in range(len(pieces) - 1)] + [False]

    # Short lead-ins ending with ':' go with the next part; short sentences with the next part of the same block;
    # other short parts with the previous one.
    merged = []
    carry = ""
    for part, cont in zip(parts, continues):
        part = carry + part
        carry = ""
        short = _length(part) < min_length
        if part.rstrip().endswith(":") and _length(part) <= lead_in_max:
            carry = part
        elif short and cont:
            carry = part
        elif merged and short and not (_DISPLAY_MATH.match(part) and merged[-1].rstrip().endswith(":")):
            merged[-1] += part
        else:
            merged.append(part)
    if carry:
        if merged:
            merged[-1] += carry
        else:
            merged.append(carry)

    if head_end:
        merged.insert(0, text[:head_end])
    assert "".join(merged) == text, "split_solution_into_parts is not lossless"
    return merged


def join_solution_parts(parts):
    """Invert `split_solution_into_parts`: `join_solution_parts(split_solution_into_parts(t)) == t`."""
    return "".join(parts)


# --- legacy splitter (produced data/processed/steps.csv) ---------------------------------------------------------


def split_solution_into_parts_legacy(text, min_length=10, max_bracket_len=100):
    """Split a solution into steps: sentences ending in '.' outside brackets, plus every \\[...\\] display block.

    This is the splitter that produced data/processed/steps.csv (moved here from notebooks/data_analysis.ipynb,
    unchanged). Not lossless: drops <think>...</think> and a leading answer header, unwraps \\[...\\] blocks longer
    than `max_bracket_len`, strips parts and drops parts of <= `min_length` characters. Known bugs (kept for
    reproducibility): after the first \\[...\\] block it stops splitting at '.' for the rest of the text, an
    unbalanced '[' (e.g. an interval "[1.5, 2)") does the same, and it never splits after "<digit>.".
    """
    cleaned_text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL | re.IGNORECASE)
    cleaned_text = re.sub(r'^\s*(\\boxed\{.*?\}|(\*\*|__)?final\s*answer(\*\*|__)?)\s*[:\-]?\s*', '', cleaned_text, flags=re.IGNORECASE)

    def handle_brackets(match):
        content = match.group(1)
        if len(content) > max_bracket_len:
            return content
        return match.group(0)

    cleaned_text = re.sub(r'\\\[(.*?)\\\]', handle_brackets, cleaned_text, flags=re.DOTALL)

    parts = []
    current = []
    in_brackets = False
    i = 0
    while i < len(cleaned_text):
        if cleaned_text[i:i+2] == '\\]':
            current.extend(['\\', ']'])
            parts.append("".join(current))
            current = []
            i += 2
            continue

        if cleaned_text[i:i+2] == '\\[':
            in_brackets = True
            current.extend(['\\', '['])
            i += 2
            continue

        char = cleaned_text[i]
        current.append(char)

        if char == '[' and (i == 0 or cleaned_text[i-1] != '\\'):
            in_brackets = True
        elif char == ']' and in_brackets:
            in_brackets = False
        elif char == '.' and not in_brackets:
            is_number_dot = (len(current) > 1 and current[-2].isdigit())
            if not is_number_dot:
                parts.append("".join(current))
                current = []

        i += 1

    if current:
        parts.append("".join(current))

    valid_parts = []
    for part in parts:
        cleaned_part = part.strip()
        if not cleaned_part:
            continue

        if len(cleaned_part) > min_length:
            valid_parts.append(cleaned_part)

    return valid_parts


# --- task: data.split_steps --------------------------------------------------------------------------------------


def split_solutions_df(solutions_df, **split_kwargs):
    """One row per step: solution_id, step_index, step_text (raw slice, lossless), char_start, char_end, n_chars
    (stripped length) and is_header (the leftover answer header up to `</think>`, always step 0 when present)."""
    import pandas as pd

    rows = []
    for solution_id, text in zip(solutions_df["solution_id"], solutions_df["solution_text"]):
        text = "" if pd.isna(text) else str(text)
        has_header = _THINK_END in text
        pos = 0
        for index, part in enumerate(split_solution_into_parts(text, **split_kwargs)):
            rows.append({
                "solution_id": solution_id,
                "step_index": index,
                "step_text": part,
                "char_start": pos,
                "char_end": pos + len(part),
                "n_chars": len(part.strip()),
                "is_header": has_header and index == 0,
            })
            pos += len(part)
    return pd.DataFrame(rows)


def run(cfg):
    """Split the solutions of data.question_ids (all solutions if null) and write output.steps."""
    from src.data import load_question_ids, read_csv
    from src.utils import ensure_parent

    data = cfg["data"]
    solutions_df = read_csv(data["solutions"])
    if data.get("question_ids"):
        solutions_df = solutions_df[solutions_df["question_id"].isin(load_question_ids(data["question_ids"]))]
    if data.get("solution_limit"):
        solutions_df = solutions_df.head(int(data["solution_limit"]))
    steps_df = split_solutions_df(solutions_df, **(cfg.get("splitter") or {}))

    # Lossless check: the steps of every solution concatenate back to its text.
    joined = steps_df.groupby("solution_id", sort=False)["step_text"].agg("".join)
    original = solutions_df.set_index("solution_id")["solution_text"].fillna("").astype(str)
    assert (joined == original.loc[joined.index]).all(), "steps do not join back to the solutions"

    path = ensure_parent(cfg["output"]["steps"])
    steps_df.to_csv(path, index=False)
    body = steps_df[~steps_df["is_header"]]
    print(f"{len(solutions_df)} solutions -> {len(steps_df)} steps ({len(body)} without headers, "
          f"median {body['n_chars'].median():.0f} chars). Wrote {path}")
