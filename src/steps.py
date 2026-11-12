"""Splitting solutions into steps."""

import re


def split_solution_into_parts(text, min_length=10, max_bracket_len=100):
    """Split a solution into steps: sentences ending in '.' outside brackets, plus every \\[...\\] display block.

    This is the splitter that produced data/processed/steps.csv (moved here from notebooks/data_analysis.ipynb,
    unchanged). Not lossless: drops <think>...</think> and a leading answer header, unwraps \\[...\\] blocks longer
    than `max_bracket_len`, strips parts and drops parts of <= `min_length` characters.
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
