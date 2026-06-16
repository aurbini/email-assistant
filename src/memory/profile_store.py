"""User profile and draft memory persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_PROFILES_PATH = Path(__file__).resolve().parent / "user_profiles.json"


def _load_profiles() -> dict:
  if _PROFILES_PATH.exists():
    with open(_PROFILES_PATH, encoding="utf-8") as f:
      return json.load(f)
  return {"default_user": {}}


def _save_profiles(data: dict) -> None:
  _PROFILES_PATH.parent.mkdir(parents=True, exist_ok=True)
  with open(_PROFILES_PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)


def get_user_profile(user_id: str = "default_user") -> dict:
  profiles = _load_profiles()
  return profiles.get(user_id, profiles.get("default_user", {}))


def update_user_profile(user_id: str, updates: dict) -> dict:
  profiles = _load_profiles()
  if user_id not in profiles:
    profiles[user_id] = {}
  profiles[user_id].update(updates)
  _save_profiles(profiles)
  return profiles[user_id]


def log_draft(
  user_id: str,
  draft: dict[str, Any],
  *,
  intent: str = "",
  tone: str = "",
) -> None:
  profiles = _load_profiles()
  if user_id not in profiles:
    profiles[user_id] = {"past_drafts": [], "edit_history": []}

  entry = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "intent": intent,
    "tone": tone,
    "subject": draft.get("subject", ""),
    "body": draft.get("body", ""),
    "model_used": draft.get("model_used", ""),
  }
  profiles[user_id].setdefault("past_drafts", []).append(entry)
  profiles[user_id]["past_drafts"] = profiles[user_id]["past_drafts"][-20:]
  _save_profiles(profiles)


def log_edit(
  user_id: str,
  original: str,
  edited: str,
  *,
  intent: str = "",
  tone: str = "",
) -> None:
  profiles = _load_profiles()
  if user_id not in profiles:
    profiles[user_id] = {"past_drafts": [], "edit_history": []}

  entry = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "intent": intent,
    "tone": tone,
    "original_length": len(original),
    "edited_length": len(edited),
    "edit_ratio": round(len(edited) / max(len(original), 1), 2),
  }
  profiles[user_id].setdefault("edit_history", []).append(entry)
  profiles[user_id]["edit_history"] = profiles[user_id]["edit_history"][-50:]
  _save_profiles(profiles)


def get_style_hints(user_id: str = "default_user") -> dict:
  profile = get_user_profile(user_id)
  edits = profile.get("edit_history", [])
  drafts = profile.get("past_drafts", [])

  preferred_tones = [d.get("tone") for d in drafts if d.get("tone")]
  tone_counts: dict[str, int] = {}
  for t in preferred_tones:
    tone_counts[t] = tone_counts.get(t, 0) + 1

  return {
    "default_tone": profile.get("style_preferences", {}).get("default_tone", "formal"),
    "sign_off": profile.get("style_preferences", {}).get("sign_off", "Best regards"),
    "signature_block": profile.get("style_preferences", {}).get("signature_block", ""),
    "most_used_tone": max(tone_counts, key=tone_counts.get) if tone_counts else "formal",
    "total_drafts": len(drafts),
    "total_edits": len(edits),
    "name": profile.get("name", ""),
    "company": profile.get("company", ""),
    "role": profile.get("role", ""),
  }
