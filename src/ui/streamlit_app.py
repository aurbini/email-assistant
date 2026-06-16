"""Streamlit UI for the Email Assistant."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
  sys.path.insert(0, str(ROOT))


def _load_secrets() -> None:
  """Load API key from Streamlit secrets (Cloud) or local secrets.toml."""
  try:
    key = st.secrets.get("OPENAI_API_KEY")
    if key and not os.getenv("OPENAI_API_KEY"):
      os.environ["OPENAI_API_KEY"] = key
  except Exception:
    pass


_load_secrets()

from src.agents.intent_detection_agent import INTENT_CATEGORIES  # noqa: E402
from src.agents.tone_stylist_agent import TONE_MODES  # noqa: E402
from src.memory.profile_store import (  # noqa: E402
  get_style_hints,
  get_user_profile,
  log_edit,
  update_user_profile,
)
from src.workflow.langgraph_flow import generate_email  # noqa: E402

st.set_page_config(
  page_title="Email Assistant",
  page_icon="✉️",
  layout="wide",
  initial_sidebar_state="expanded",
)

st.markdown(
  """
  <style>
    .main-header { font-size: 2rem; font-weight: 700; margin-bottom: 0.25rem; }
    .sub-header { color: #6b7280; margin-bottom: 1.5rem; }
    .agent-pill {
      display: inline-block; padding: 4px 12px; margin: 2px;
      border-radius: 16px; background: #e0e7ff; color: #3730a3;
      font-size: 0.8rem;
    }
    .metric-card {
      background: #f9fafb; border-radius: 8px; padding: 12px;
      border: 1px solid #e5e7eb;
    }
  </style>
  """,
  unsafe_allow_html=True,
)

AGENT_PIPELINE = [
  "Input Parser",
  "Intent Detection",
  "Tone Stylist",
  "Personalization",
  "Draft Writer",
  "Review & Validator",
  "Router & Memory",
]


def render_pipeline(active_step: int = -1) -> None:
  pills = []
  for i, agent in enumerate(AGENT_PIPELINE):
    style = "background:#4f46e5;color:white;" if i <= active_step else ""
    pills.append(f'<span class="agent-pill" style="{style}">{agent}</span>')
  st.markdown(" ".join(pills), unsafe_allow_html=True)


def _find_system_font(*names: str) -> Path | None:
  import sys

  font_dirs: list[Path] = []
  if sys.platform == "win32":
    font_dirs.append(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts")
  elif sys.platform == "darwin":
    font_dirs.extend([
      Path("/System/Library/Fonts/Supplemental"),
      Path("/Library/Fonts"),
    ])
  else:
    font_dirs.extend([
      Path("/usr/share/fonts/truetype/dejavu"),
      Path("/usr/share/fonts/truetype/liberation"),
    ])

  for font_dir in font_dirs:
    for name in names:
      candidate = font_dir / name
      if candidate.exists():
        return candidate
  return None


def _normalize_pdf_text(text: str) -> str:
  """Replace common Unicode punctuation unsupported by built-in PDF fonts."""
  replacements = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2026": "...",
    "\u00a0": " ",
  }
  for old, new in replacements.items():
    text = text.replace(old, new)
  return text


def export_pdf(subject: str, body: str) -> bytes:
  from fpdf import FPDF

  pdf = FPDF()
  pdf.add_page()

  regular = _find_system_font("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
  bold = _find_system_font("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")

  if regular:
    pdf.add_font("EmailFont", "", str(regular))
    if bold:
      pdf.add_font("EmailFont", "B", str(bold))
      pdf.set_font("EmailFont", "B", 14)
    else:
      pdf.set_font("EmailFont", size=14)
    pdf.multi_cell(0, 8, f"Subject: {subject}")
    pdf.ln(4)
    pdf.set_font("EmailFont", size=11)
    pdf.multi_cell(0, 6, body)
  else:
    subject = _normalize_pdf_text(subject)
    body = _normalize_pdf_text(body)
    pdf.set_font("Helvetica", "B", 14)
    pdf.multi_cell(0, 8, f"Subject: {subject}")
    pdf.ln(4)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 6, body)

  return bytes(pdf.output())


def main() -> None:
  st.markdown('<p class="main-header">✉️ Agentic Email Assistant</p>', unsafe_allow_html=True)
  st.markdown(
    '<p class="sub-header">Multi-agent pipeline for context-aware email drafting</p>',
    unsafe_allow_html=True,
  )

  with st.sidebar:
    st.header("Profile")
    profile = get_user_profile()
    style_hints = get_style_hints()

  with st.sidebar:
    name = st.text_input("Your Name", value=profile.get("name", ""))
    company = st.text_input("Company", value=profile.get("company", ""))
    role = st.text_input("Role", value=profile.get("role", ""))
    sign_off = st.text_input(
      "Default Sign-off",
      value=profile.get("style_preferences", {}).get("sign_off", "Best regards"),
    )

    if st.button("Save Profile"):
      update_user_profile(
        "default_user",
        {
          "name": name,
          "company": company,
          "role": role,
          "style_preferences": {
            **profile.get("style_preferences", {}),
            "sign_off": sign_off,
          },
        },
      )
      st.success("Profile saved!")

    st.divider()
    st.metric("Drafts Generated", style_hints.get("total_drafts", 0))
    st.metric("Edits Logged", style_hints.get("total_edits", 0))
    st.caption(f"Preferred tone: **{style_hints.get('most_used_tone', 'formal')}**")

  col_input, col_output = st.columns([1, 1])

  with col_input:
    st.subheader("Compose")
    prompt = st.text_area(
      "What do you want to say?",
      height=150,
      placeholder="e.g., Follow up with Sarah about the Q3 proposal and suggest a call next week...",
    )

    meta_col1, meta_col2 = st.columns(2)
    with meta_col1:
      recipient = st.text_input("Recipient (optional)", placeholder="Sarah Chen")
    with meta_col2:
      purpose = st.text_input("Purpose (optional)", placeholder="Follow-up")

    tone_col, intent_col = st.columns(2)
    with tone_col:
      tone = st.selectbox("Tone", TONE_MODES, index=TONE_MODES.index("formal"))
    with intent_col:
      intent_options = ["auto"] + INTENT_CATEGORIES
      intent = st.selectbox("Intent", intent_options, index=0)

    generate_btn = st.button("Generate Email", type="primary", use_container_width=True)

  with col_output:
    st.subheader("Pipeline")
    render_pipeline()

  if generate_btn:
    if not prompt.strip():
      st.error("Please enter a prompt describing the email you want to write.")
    else:
      with st.spinner("Running multi-agent pipeline..."):
        result = generate_email(
          prompt,
          tone,
          intent=intent,
          metadata={"recipient": recipient, "purpose": purpose, "company": company},
        )

      st.session_state["result"] = result
      st.session_state["edited_body"] = result.get("final_body", "")
      st.session_state["subject"] = result.get("subject", "")

  if "result" in st.session_state:
    result = st.session_state["result"]
    render_pipeline(active_step=6)

    with col_output:
      st.subheader("Generated Email")

      subject = st.text_input("Subject", value=st.session_state.get("subject", ""))
      edited_body = st.text_area(
        "Email Body (editable)",
        value=st.session_state.get("edited_body", ""),
        height=300,
        key="body_editor",
      )

      btn_col1, btn_col2, btn_col3 = st.columns(3)
      with btn_col1:
        if st.button("Copy to Clipboard", use_container_width=True):
          full_text = f"Subject: {subject}\n\n{edited_body}"
          st.code(full_text, language=None)
          st.toast("Email displayed above — select and copy!")

      with btn_col2:
        mailto = (
          f"mailto:{recipient}?subject={subject.replace(' ', '%20')}"
          f"&body={edited_body.replace(chr(10), '%0A').replace(' ', '%20')}"
        )
        st.link_button("Open in Email Client", mailto, use_container_width=True)

      with btn_col3:
        try:
          pdf_bytes = export_pdf(subject, edited_body)
          st.download_button(
            "Export PDF",
            data=pdf_bytes,
            file_name="email_draft.pdf",
            mime="application/pdf",
            use_container_width=True,
          )
        except Exception as exc:
          st.download_button(
            "Export PDF",
            data=b"",
            file_name="email_draft.pdf",
            mime="application/pdf",
            use_container_width=True,
            disabled=True,
          )
          st.caption(f"PDF export unavailable: {exc}")

      if st.button("Save Edit to Memory"):
        original = result.get("final_body", "")
        if edited_body != original:
          log_edit(
            "default_user",
            original,
            edited_body,
            intent=result.get("intent", ""),
            tone=tone,
          )
          st.success("Edit logged — future drafts will learn from your style!")
        else:
          st.info("No changes detected.")

    with st.expander("Agent Details & Validation"):
      detail_col1, detail_col2, detail_col3 = st.columns(3)
      with detail_col1:
        st.markdown("**Detected Intent**")
        st.write(result.get("intent", "—"))
        st.caption(f"Confidence: {result.get('intent_confidence', 0):.0%}")
      with detail_col2:
        st.markdown("**Review Scores**")
        review = result.get("review_result", {})
        st.write(f"Grammar: {review.get('grammar_score', 0):.0%}")
        st.write(f"Tone: {review.get('tone_alignment', 0):.0%}")
        st.write(f"Coherence: {review.get('coherence_score', 0):.0%}")
      with detail_col3:
        st.markdown("**Routing**")
        st.write(f"Model: `{result.get('model_used', '—')}`")
        st.write(f"Retries: {result.get('retry_count', 0)}")
        st.write(f"Decision: {result.get('route_decision', '—')}")

      if review.get("issues"):
        st.warning("Issues: " + "; ".join(review["issues"]))
      if review.get("suggestions"):
        st.info("Suggestions: " + "; ".join(review["suggestions"]))

    routing_log = result.get("routing_log", [])
    if routing_log:
      with st.expander("MCP Routing Log"):
        for entry in routing_log:
          st.code(
            f"{entry.get('from')} → {entry.get('to')}: {entry.get('reason')}",
            language=None,
          )


if __name__ == "__main__":
  main()
