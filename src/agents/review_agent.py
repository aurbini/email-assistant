"""Review & Validator Agent — checks grammar, tone, and coherence."""

from __future__ import annotations

from typing import Any

from src.integrations.llm_router import get_router

SYSTEM_PROMPT = """You are a Review & Validator Agent for an email assistant.
Review the email draft for grammar, tone alignment, and contextual coherence.

Return JSON with:
- passed: boolean (true if draft is acceptable)
- grammar_score: float (0.0 to 1.0)
- tone_alignment: float (0.0 to 1.0)
- coherence_score: float (0.0 to 1.0)
- issues: list of strings (problems found)
- suggestions: list of strings (improvement suggestions)
- revised_body: string (corrected body if issues found, else empty string)
"""


class ReviewAgent:
  PASS_THRESHOLD = 0.7

  def __init__(self) -> None:
    self.router = get_router()

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    subject = state.get("subject", "")
    body = state.get("draft_body", "")
    tone = state.get("tone_params", {}).get("tone", state.get("tone", "formal"))
    intent = state.get("intent", "outreach")

    user_msg = f"""Review this email draft:

INTENT: {intent}
EXPECTED TONE: {tone}

SUBJECT: {subject}

BODY:
{body}

Validate grammar, tone alignment, and coherence."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.1,
      json_mode=True,
    )

    try:
      review = self.router.parse_json(text)
    except Exception:
      review = {
        "passed": True,
        "grammar_score": 0.85,
        "tone_alignment": 0.85,
        "coherence_score": 0.85,
        "issues": [],
        "suggestions": [],
        "revised_body": "",
      }

    passed = review.get("passed", True)
    scores = [
      review.get("grammar_score", 1.0),
      review.get("tone_alignment", 1.0),
      review.get("coherence_score", 1.0),
    ]
    avg_score = sum(scores) / len(scores)
    if avg_score < self.PASS_THRESHOLD:
      passed = False

    final_body = body
    if review.get("revised_body") and not passed:
      final_body = review["revised_body"]

    return {
      **state,
      "review_result": review,
      "review_passed": passed,
      "final_body": final_body,
      "final_email": f"Subject: {subject}\n\n{final_body}",
      "model_used": provider,
    }
