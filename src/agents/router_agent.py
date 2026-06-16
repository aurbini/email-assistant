"""Routing & Memory Agent — manages fallback flow and draft logging."""

from __future__ import annotations

from typing import Any, Literal

from src.integrations.llm_router import get_router
from src.memory.profile_store import log_draft

RouteDecision = Literal["retry", "accept", "fallback_draft"]


class RouterAgent:
  MAX_RETRIES = 2

  def __init__(self) -> None:
    self.router = get_router()

  def decide(self, state: dict[str, Any]) -> RouteDecision:
    retry_count = state.get("retry_count", 0)
    review_passed = state.get("review_passed", True)
    errors = state.get("errors", [])

    if errors and retry_count < self.MAX_RETRIES:
      return "retry"

    if not review_passed and retry_count < self.MAX_RETRIES:
      return "retry"

    if not review_passed and retry_count >= self.MAX_RETRIES:
      return "fallback_draft"

    return "accept"

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    decision = self.decide(state)

    if decision == "retry":
      return {
        **state,
        "retry_count": state.get("retry_count", 0) + 1,
        "route_decision": "retry",
        "routing_log": self.router.routing_log,
      }

    if decision == "fallback_draft":
      body = state.get("draft_body", state.get("final_body", ""))
      subject = state.get("subject", "Email")
      return {
        **state,
        "final_body": body,
        "final_email": f"Subject: {subject}\n\n{body}",
        "review_passed": True,
        "route_decision": "fallback_draft",
        "routing_log": self.router.routing_log,
      }

    user_id = state.get("user_id", "default_user")
    log_draft(
      user_id,
      {
        "subject": state.get("subject", ""),
        "body": state.get("final_body", ""),
        "model_used": state.get("model_used", ""),
      },
      intent=state.get("intent", ""),
      tone=state.get("tone", ""),
    )

    return {
      **state,
      "route_decision": "accept",
      "routing_log": self.router.routing_log,
    }
