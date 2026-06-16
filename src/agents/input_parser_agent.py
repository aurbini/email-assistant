"""Input Parsing Agent — validates prompt and extracts structured context."""

from __future__ import annotations

from typing import Any

from src.integrations.llm_router import get_router

SYSTEM_PROMPT = """You are an Input Parsing Agent for an email assistant.
Extract and normalize the user's email request into structured JSON.

Return JSON with these fields:
- recipient: string (name or email if mentioned, else "")
- subject_hint: string (suggested subject if inferable)
- key_points: list of strings (main points to cover)
- constraints: list of strings (length limits, deadlines, etc.)
- normalized_prompt: string (cleaned version of user intent)
- sender_context: string (any context about the sender's goal)
"""


class InputParserAgent:
  def __init__(self) -> None:
    self.router = get_router()

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    raw_prompt = state.get("raw_prompt", "").strip()
    metadata = state.get("metadata", {})

    if not raw_prompt:
      return {
        **state,
        "errors": state.get("errors", []) + ["Prompt cannot be empty"],
        "parsed_input": {},
      }

    user_msg = f"""User prompt: {raw_prompt}

Optional metadata:
- Recipient: {metadata.get('recipient', 'not specified')}
- Company: {metadata.get('company', 'not specified')}
- Purpose: {metadata.get('purpose', 'not specified')}

Parse and normalize this email request."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.1,
      json_mode=True,
    )

    try:
      parsed = self.router.parse_json(text)
    except Exception:
      parsed = {
        "recipient": metadata.get("recipient", ""),
        "subject_hint": "",
        "key_points": [raw_prompt],
        "constraints": [],
        "normalized_prompt": raw_prompt,
        "sender_context": "",
      }

    parsed.setdefault("recipient", metadata.get("recipient", ""))
    parsed.setdefault("normalized_prompt", raw_prompt)

    return {
      **state,
      "parsed_input": parsed,
      "model_used": provider,
    }
