"""Tone Stylist Agent — adjusts tone using tokenized style prompts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.integrations.llm_router import get_router

TONE_MODES = ["formal", "casual", "assertive", "friendly", "empathetic"]

SYSTEM_PROMPT = f"""You are a Tone Stylist Agent for an email assistant.
Given an intent and desired tone, produce style guidelines for the draft writer.

Available tones: {', '.join(TONE_MODES)}

Return JSON with:
- tone: string (the applied tone)
- style_notes: string (how to write in this tone)
- vocabulary_level: string (e.g., professional, conversational)
- sentence_structure: string (guidance on sentence style)
- opening_style: string (how to open the email)
- closing_style: string (how to close the email)
- avoid: list of strings (phrases or styles to avoid)
"""


class ToneStylistAgent:
  def __init__(self) -> None:
    self.router = get_router()
    self._samples_dir = Path(__file__).resolve().parents[2] / "data" / "tone_samples"

  def _load_tone_sample(self, tone: str) -> str:
    sample_path = self._samples_dir / f"{tone}.txt"
    if sample_path.exists():
      return sample_path.read_text(encoding="utf-8")
    return ""

  def run(self, state: dict[str, Any]) -> dict[str, Any]:
    tone = state.get("tone", "formal")
    intent = state.get("intent", "outreach")
    sample = self._load_tone_sample(tone)

    user_msg = f"""Intent: {intent}
Desired tone: {tone}

Reference sample for this tone:
{sample or 'No sample available — use best judgment.'}

Generate style guidelines for writing this email."""

    text, provider = self.router.complete(
      user_msg,
      system=SYSTEM_PROMPT,
      temperature=0.3,
      json_mode=True,
    )

    try:
      tone_params = self.router.parse_json(text)
    except Exception:
      tone_params = {
        "tone": tone,
        "style_notes": f"Write in a {tone} tone.",
        "vocabulary_level": "professional",
        "sentence_structure": "clear and direct",
        "opening_style": "appropriate greeting",
        "closing_style": "professional sign-off",
        "avoid": [],
      }

    tone_params["tone"] = tone
    return {**state, "tone_params": tone_params, "model_used": provider}
