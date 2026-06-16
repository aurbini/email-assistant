"""Draft Writer Agent — generates the main email body."""

from __future__ import annotations

from typing import Any

from src.integrations.llm_router import get_router

SYSTEM_PROMPT = """You are a Draft Writer Agent for an email assistant.
Write a complete, polished email based on the provided context.

Return JSON with:
- subject: string (email subject line)
- body: string (full email body including greeting and sign-off)
- structure: list of strings (section headings used)
"""


class DraftWriterAgent:
  def __init__(self) -> None:
    self.router = get_router()

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    parsed = state.get("parsed_input", {})
    intent = state.get("intent", "outreach")
    tone_params = state.get("tone_params", {})
    personalized = state.get("personalized_context", {})

    user_msg = f"""Write an email with these specifications:

INTENT: {intent}
TONE: {tone_params.get('tone', 'formal')}
STYLE NOTES: {tone_params.get('style_notes', '')}
VOCABULARY: {tone_params.get('vocabulary_level', 'professional')}
OPENING: {tone_params.get('opening_style', '')}
CLOSING: {tone_params.get('closing_style', '')}
AVOID: {', '.join(tone_params.get('avoid', []))}

USER REQUEST: {parsed.get('normalized_prompt', state.get('raw_prompt', ''))}
KEY POINTS: {', '.join(parsed.get('key_points', []))}
SUBJECT HINT: {parsed.get('subject_hint', '')}
CONSTRAINTS: {', '.join(parsed.get('constraints', []))}

SENDER: {personalized.get('sender_name', '')} ({personalized.get('sender_role', '')})
COMPANY: {personalized.get('sender_company', '')}
RECIPIENT: {personalized.get('recipient_context', parsed.get('recipient', ''))}
SIGN-OFF: {personalized.get('sign_off', 'Best regards')}
SIGNATURE: {personalized.get('signature_block', '')}
PERSONALIZATION: {personalized.get('personalization_notes', '')}

Write a complete email with subject and body."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.7,
      json_mode=True,
    )

    draft_structure: list[str] = []
    try:
      draft_data = self.router.parse_json(text)
      subject = draft_data.get("subject", parsed.get("subject_hint", "Email"))
      body = draft_data.get("body", "")
      draft_structure = draft_data.get("structure", [])
    except Exception:
      subject = parsed.get("subject_hint", "Follow-up")
      body = text

    if not body.strip():
      body = text

    return {
      **state,
      "subject": subject,
      "draft_body": body,
      "draft_structure": draft_structure,
      "model_used": provider,
    }
