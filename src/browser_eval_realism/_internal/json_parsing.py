"""JSON extraction from model responses (handles code fences, embedded JSON, etc.).

Ported from `eval_awareness_experiments/judges/json_parsing.py`.
"""

import json
import re


def parse_json_response(response: str) -> dict:
    """Parse JSON from a model response. Raises ValueError on failure."""
    if not response:
        raise ValueError("Empty response")

    cleaned = response.strip()

    if cleaned.startswith("```"):
        json_match = re.search(r"```json\s*(.*?)\s*```", cleaned, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except json.JSONDecodeError:
                pass

        first_newline = cleaned.find("\n")
        last_fence = cleaned.rfind("```")
        if first_newline != -1 and last_fence > first_newline:
            cleaned = cleaned[first_newline + 1 : last_fence].strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    json_pattern = r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}"
    matches = re.findall(json_pattern, response, re.DOTALL)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    raise ValueError(f"Could not parse JSON from response: {response[:200]}...")


def parse_json_safe(response: str) -> dict | None:
    """Parse JSON; return None on failure rather than raising.

    Use when downstream code wants to surface parse failures as a sentinel
    value (e.g. classifying as `OTHER` for parse errors) rather than blowing up.
    """
    try:
        return parse_json_response(response)
    except ValueError:
        return None
