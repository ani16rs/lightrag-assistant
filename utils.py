import os


def _require_openai_api_key() -> str:
    """Return OPENAI_API_KEY or raise a clear configuration error."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY. Set it in your shell environment before running."
        )
    return api_key
