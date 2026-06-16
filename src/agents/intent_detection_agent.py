"""Intent Detection Agent — classifies email intent."""

from __future__ import annotations

from typing import Any

from src.integrations.llm_router import get_router

INTENT_CATEGORIES = [
  "outreach",
  "follow_up",
  "apology",
  "information",
  "internal_update",
  "meeting_request",
  "thank_you",
  "negotiation",
  "introduction",
]

SYSTEM_PROMPT = f"""You are an Intent Detection Agent for an email assistant.
Classify the email intent into one of these categories:
{', '.join(INTENT_CATEGORIES)}

Return JSON with:
- intent: string (one of the categories above)
- confidence: float (0.0 to 1.0)
- sub_intent: string (more specific description)
- rationale: string (brief explanation)
"""


class IntentDetectionAgent:
  def __init__(self) -> None:
    self.router = get_router()

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    parsed = state.get("parsed_input", {})
    override = state.get("intent_override")

    if override and override != "auto":
      return {**state, "intent": override, "intent_confidence": 1.0}

    prompt_text = parsed.get("normalized_prompt", state.get("raw_prompt", ""))
    key_points = parsed.get("key_points", [])

    user_msg = f"""Email request: {prompt_text}

Key points: {', '.join(key_points) if key_points else 'none'}

Classify the intent of this email."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.0,
      json_mode=True,
    )

    try:
      result = self.router.parse_json(text)
      intent = result.get("intent", "outreach")
      if intent not in INTENT_CATEGORIES:
        intent = "outreach"
    except Exception:
      intent = "outreach"
      result = {"confidence": 0.5, "sub_intent": "general", "rationale": "fallback"}

    return {
      **state,
      "intent": intent,
      "intent_confidence": result.get("confidence", 0.5),
      "intent_details": result,
      "model_used": provider,
    }
