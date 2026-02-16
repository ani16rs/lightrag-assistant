"""
Orchestrator ("Brain") for classifying user intent into SEARCH vs UPDATE.
"""

import json
from typing import Any

from openai import OpenAI
from utils import _require_openai_api_key
from configs import LLM_MODEL

def _coerce_json_object(text: str) -> dict[str, Any]:
    """
    Parse model output into a JSON object.
    Handles plain JSON and simple fenced markdown wrappers.
    """
    payload = text.strip()

    # Remove markdown code fences if present
    if payload.startswith("```"):
        # Strip opening ```json or just ```
        lines = payload.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines[-1].startswith("```"):
            lines = lines[:-1]
        payload = "\n".join(lines)

    try:
        data = json.loads(payload)
    except json.JSONDecodeError as e:
        raise ValueError(f"Model output was not valid JSON: {payload}") from e
        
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
        "You are an intent classifier for a graph-memory assistant. "
        "Your job is to distinguish between retrieval queries and new information.\n\n"
        "RULES:\n"
        "1. Return ONLY a JSON object.\n"
        "2. If the user asks a question, return: {\"action\": \"SEARCH\", \"query\": \"refined search query\"}\n"
        "3. If the user states a fact or provides new info, return: {\"action\": \"UPDATE\", \"content\": \"extracted facts to memorize\"}\n\n"
        "EXAMPLES:\n"
        "User: 'Who is the CEO?' -> {\"action\": \"SEARCH\", \"query\": \"CEO of the company\"}\n"
        "User: 'The CEO is Jane Doe.' -> {\"action\": \"UPDATE\", \"content\": \"The CEO is Jane Doe.\"}\n"
        "User: 'Apples are red.' -> {\"action\": \"UPDATE\", \"content\": \"Apples are red.\"}"
    )

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ],
        # Force JSON mode to prevent parsing errors
        response_format={"type": "json_object"} 
    )

    content = response.choices[0].message.content or ""
    parsed = _coerce_json_object(content)

    action = parsed.get("action")
    if action not in {"SEARCH", "UPDATE"}:
        raise ValueError(f"Invalid action '{action}'. Expected SEARCH or UPDATE.")

    # --- Robustness Fixes ---
    
    # Fix 1: If model returns UPDATE but uses 'query' key, swap it to 'content'
    if action == "UPDATE" and "content" not in parsed and "query" in parsed:
        parsed["content"] = parsed["query"]
        
    # Fix 2: If model returns SEARCH but uses 'content' key, swap it to 'query'
    if action == "SEARCH" and "query" not in parsed and "content" in parsed:
        parsed["query"] = parsed["content"]

    # Final Validation
    if action == "SEARCH" and not isinstance(parsed.get("query"), str):
        raise ValueError(f"SEARCH action missing 'query' string. Got: {parsed}")
    if action == "UPDATE" and not isinstance(parsed.get("content"), str):
        raise ValueError(f"UPDATE action missing 'content' string. Got: {parsed}")

    return parsed