"""
Orchestrator ("Brain") for classifying user intent into SEARCH vs UPDATE.
"""

import json
import os
from typing import Any

from openai import OpenAI


MODEL_NAME = "gpt-5-nano"


def _require_openai_api_key() -> str:
    """Return OPENAI_API_KEY or raise a clear configuration error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in your shell environment before running."
        )
    return api_key


def _coerce_json_object(text: str) -> dict[str, Any]:
    """
    Parse model output into a JSON object.

    Handles plain JSON and simple fenced markdown wrappers.
    """
    payload = text.strip()

    if payload.startswith("```"):
        payload = payload.strip("`")
        if payload.startswith("json"):
            payload = payload[4:].strip()

    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Model output was not a JSON object.")
    return data


def decide_action(user_input: str) -> dict[str, Any]:
    """
    Classify user input as SEARCH or UPDATE using OpenAI.

    Returns:
        dict with one of:
        - {"action": "SEARCH", "query": "..."}
        - {"action": "UPDATE", "content": "..."}
    """
    client = OpenAI(api_key=_require_openai_api_key())

    system_prompt = (
        "You are an intent classifier for a graph-memory assistant.\n"
        "Return ONLY valid JSON with no extra text.\n"
        "Choose exactly one schema:\n"
        '1) {"action": "SEARCH", "query": "refined search query"}\n'
        '2) {"action": "UPDATE", "content": "extracted facts"}\n'
        "Use SEARCH if the user asks for information.\n"
        "Use UPDATE if the user provides new facts or corrections.\n"
        "Do not include markdown code fences."
    )

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
    )

    content = response.choices[0].message.content or ""
    parsed = _coerce_json_object(content)

    action = parsed.get("action")
    if action not in {"SEARCH", "UPDATE"}:
        raise ValueError("Invalid action returned by model. Expected SEARCH or UPDATE.")

    if action == "SEARCH" and not isinstance(parsed.get("query"), str):
        raise ValueError("SEARCH action requires a string field: query.")
    if action == "UPDATE" and not isinstance(parsed.get("content"), str):
        raise ValueError("UPDATE action requires a string field: content.")

    return parsed
