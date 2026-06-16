"""OpenAI client wrapper."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from src.integrations.llm_router import load_mcp_config

load_dotenv()


def get_openai_client():
  from openai import OpenAI

  api_key = os.getenv("OPENAI_API_KEY")
  if not api_key:
    raise ValueError("OPENAI_API_KEY not set")
  return OpenAI(api_key=api_key)


def get_primary_model() -> str:
  config = load_mcp_config()
  return config.get("models", {}).get("openai", {}).get("default", "gpt-4o-mini")
