"""Unified LLM client using OpenAI with model-level fallback."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

load_dotenv()

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "mcp.yaml"


def load_mcp_config() -> dict:
  if _CONFIG_PATH.exists():
    with open(_CONFIG_PATH, encoding="utf-8") as f:
      return yaml.safe_load(f) or {}
  return {}


class LLMRouter:
  """Routes LLM calls via OpenAI with optional model fallback."""

  def __init__(self) -> None:
    self.config = load_mcp_config()
    self.routing_log: list[dict] = []

  def _log_switch(self, from_model: str, to_model: str, reason: str) -> None:
    entry = {"from": from_model, "to": to_model, "reason": reason}
    self.routing_log.append(entry)
    if self.config.get("logging", {}).get("log_model_switches", True):
      print(f"[MCP Router] {from_model} -> {to_model}: {reason}")

  def complete(
    self,
    prompt: str,
    system: str = "",
    temperature: float = 0.5,
    provider: str | None = None,  # noqa: ARG002 — kept for agent API compatibility
    json_mode: bool = False,
  ) -> tuple[str, str]:
    """Returns (response_text, model_used)."""
    models = self.config.get("models", {}).get("openai", {})
    primary_model = models.get("default", "gpt-4o-mini")
    fallback_model = models.get("fallback", "gpt-3.5-turbo")

    for model in [primary_model, fallback_model]:
      try:
        text = self._call_openai(prompt, system, temperature, json_mode, model)
        return text, model
      except Exception as exc:
        if model == primary_model:
          self._log_switch(primary_model, fallback_model, str(exc))
        else:
          raise
    raise RuntimeError("All OpenAI models failed")

  def _call_openai(
    self,
    prompt: str,
    system: str,
    temperature: float,
    json_mode: bool,
    model: str,
  ) -> str:
    from openai import OpenAI

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key or api_key.startswith("your_"):
      return self._mock_response(prompt, system)

    client = OpenAI(api_key=api_key)
    messages = []
    if system:
      messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    kwargs: dict[str, Any] = {
      "model": model,
      "messages": messages,
      "temperature": temperature,
    }
    if json_mode:
      kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content or ""

  def _mock_response(self, prompt: str, system: str) -> str:
    """Deterministic mock for demo without API keys."""
    sys_lower = system.lower()

    if "input parsing agent" in sys_lower:
      return json.dumps({
        "recipient": "recipient@example.com",
        "subject_hint": "Follow-up on our conversation",
        "key_points": ["Thank them for their time", "Propose next steps"],
        "constraints": [],
        "normalized_prompt": prompt[:500],
        "sender_context": "",
      })

    if "intent detection agent" in sys_lower:
      return json.dumps({
        "intent": "outreach",
        "confidence": 0.85,
        "sub_intent": "introduction",
        "rationale": "Mock classification for demo mode",
      })

    if "tone stylist agent" in sys_lower:
      return json.dumps({
        "tone": "formal",
        "style_notes": "Professional and concise",
        "vocabulary_level": "professional",
        "sentence_structure": "clear and direct",
        "opening_style": "formal greeting",
        "closing_style": "professional sign-off",
        "avoid": ["slang", "overly casual phrases"],
      })

    if "personalization agent" in sys_lower:
      return json.dumps({
        "sender_name": "Alex Morgan",
        "sender_role": "Product Manager",
        "sender_company": "Acme Corp",
        "sign_off": "Best regards",
        "signature_block": "Alex Morgan\nProduct Manager | Acme Corp",
        "personalization_notes": "Reference prior conversation where relevant",
        "recipient_context": "Professional contact",
        "prior_context": "No prior drafts",
      })

    if "draft writer agent" in sys_lower:
      return json.dumps({
        "subject": "Follow-up on our conversation",
        "body": (
          "Dear Colleague,\n\n"
          "Thank you for taking the time to connect. I wanted to follow up on our recent "
          "discussion and share a few thoughts on next steps.\n\n"
          "Please let me know if you have any questions or would like to schedule a call.\n\n"
          "Best regards,\nAlex Morgan"
        ),
        "structure": ["Greeting", "Main point", "Call to action", "Sign-off"],
      })

    if "review & validator agent" in sys_lower:
      return json.dumps({
        "passed": True,
        "grammar_score": 0.92,
        "tone_alignment": 0.88,
        "coherence_score": 0.90,
        "issues": [],
        "suggestions": [],
        "revised_body": "",
      })

    return (
      "Dear Colleague,\n\n"
      "Thank you for taking the time to connect. I wanted to follow up on our recent "
      "discussion and share a few thoughts on next steps.\n\n"
      "Please let me know if you have any questions or would like to schedule a call.\n\n"
      "Best regards"
    )

  @staticmethod
  def parse_json(text: str) -> dict:
    text = text.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
      return json.loads(match.group())
    return json.loads(text)


_router: LLMRouter | None = None


def get_router() -> LLMRouter:
  global _router
  if _router is None:
    _router = LLMRouter()
  return _router
