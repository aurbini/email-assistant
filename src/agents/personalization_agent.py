"""Personalization Agent — injects user profile and prior context."""

from __future__ import annotations

from typing import Any

from src.integrations.llm_router import get_router
from src.memory.profile_store import get_style_hints, get_user_profile

SYSTEM_PROMPT = """You are a Personalization Agent for an email assistant.
Merge user profile data and context into personalized writing instructions.

Return JSON with:
- sender_name: string
- sender_role: string
- sender_company: string
- sign_off: string
- signature_block: string
- personalization_notes: string (how to personalize this specific email)
- recipient_context: string (what we know about the recipient)
- prior_context: string (relevant context from past interactions)
"""


class PersonalizationAgent:
  def __init__(self) -> None:
    self.router = get_router()

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    user_id = state.get("user_id", "default_user")
    profile = get_user_profile(user_id)
    style_hints = get_style_hints(user_id)
    parsed = state.get("parsed_input", {})
    metadata = state.get("metadata", {})

    past_drafts = profile.get("past_drafts", [])[-3:]
    past_summary = "\n".join(
      f"- [{d.get('intent', '?')}] {d.get('subject', 'no subject')}"
      for d in past_drafts
    ) or "No prior drafts."

    user_msg = f"""User profile:
- Name: {profile.get('name', style_hints.get('name', ''))}
- Role: {profile.get('role', style_hints.get('role', ''))}
- Company: {profile.get('company', style_hints.get('company', ''))}
- Preferred tone: {style_hints.get('most_used_tone', 'formal')}

Recipient: {parsed.get('recipient') or metadata.get('recipient', 'unknown')}
Metadata: {metadata}

Recent drafts:
{past_summary}

Create personalization context for the email draft."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.2,
      json_mode=True,
    )

    try:
      personalized = self.router.parse_json(text)
    except Exception:
      prefs = profile.get("style_preferences", {})
      personalized = {
        "sender_name": profile.get("name", ""),
        "sender_role": profile.get("role", ""),
        "sender_company": profile.get("company", ""),
        "sign_off": prefs.get("sign_off", "Best regards"),
        "signature_block": prefs.get("signature_block", ""),
        "personalization_notes": "Use sender profile for sign-off.",
        "recipient_context": parsed.get("recipient", ""),
        "prior_context": past_summary,
      }

    return {**state, "personalized_context": personalized, "model_used": provider}
