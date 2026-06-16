"""LangGraph multi-agent email generation workflow."""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph import END, StateGraph

from src.agents.draft_writer_agent import DraftWriterAgent
from src.agents.input_parser_agent import InputParserAgent
from src.agents.intent_detection_agent import IntentDetectionAgent
from src.agents.personalization_agent import PersonalizationAgent
from src.agents.review_agent import ReviewAgent
from src.agents.router_agent import RouterAgent
from src.agents.tone_stylist_agent import ToneStylistAgent


def merge_errors(left: list[str], right: list[str]) -> list[str]:
  return left + right


class EmailState(TypedDict, total=False):
  raw_prompt: str
  tone: str
  intent_override: str
  metadata: dict
  user_id: str
  parsed_input: dict
  intent: str
  intent_confidence: float
  intent_details: dict
  tone_params: dict
  personalized_context: dict
  subject: str
  draft_body: str
  draft_structure: list
  review_result: dict
  review_passed: bool
  final_body: str
  final_email: str
  errors: Annotated[list[str], merge_errors]
  retry_count: int
  route_decision: str
  routing_log: list
  model_used: str


class EmailWorkflow:
  def __init__(self) -> None:
    self.input_parser = InputParserAgent()
    self.intent_detector = IntentDetectionAgent()
    self.tone_stylist = ToneStylistAgent()
    self.personalizer = PersonalizationAgent()
    self.draft_writer = DraftWriterAgent()
    self.reviewer = ReviewAgent()
    self.router = RouterAgent()
    self.graph = self._build_graph()

  def _build_graph(self):
    workflow = StateGraph(EmailState)

    workflow.add_node("parse_input", self._parse_input)
    workflow.add_node("detect_intent", self._detect_intent)
    workflow.add_node("style_tone", self._style_tone)
    workflow.add_node("personalize", self._personalize)
    workflow.add_node("write_draft", self._write_draft)
    workflow.add_node("review", self._review)
    workflow.add_node("route", self._route)

    workflow.set_entry_point("parse_input")
    workflow.add_edge("parse_input", "detect_intent")
    workflow.add_edge("detect_intent", "style_tone")
    workflow.add_edge("style_tone", "personalize")
    workflow.add_edge("personalize", "write_draft")
    workflow.add_edge("write_draft", "review")
    workflow.add_edge("review", "route")

    workflow.add_conditional_edges(
      "route",
      self._route_next,
      {
        "retry": "write_draft",
        "accept": END,
        "fallback_draft": END,
      },
    )

    return workflow.compile()

  def _parse_input(self, state: EmailState) -> EmailState:
    return self.input_parser.run(dict(state))

  def _detect_intent(self, state: EmailState) -> EmailState:
    if state.get("errors"):
      return state
    return self.intent_detector.run(dict(state))

  def _style_tone(self, state: EmailState) -> EmailState:
    if state.get("errors"):
      return state
    return self.tone_stylist.run(dict(state))

  def _personalize(self, state: EmailState) -> EmailState:
    if state.get("errors"):
      return state
    return self.personalizer.run(dict(state))

  def _write_draft(self, state: EmailState) -> EmailState:
    if state.get("errors"):
      return state
    return self.draft_writer.run(dict(state))

  def _review(self, state: EmailState) -> EmailState:
    if state.get("errors"):
      return state
    return self.reviewer.run(dict(state))

  def _route(self, state: EmailState) -> EmailState:
    return self.router.run(dict(state))

  def _route_next(self, state: EmailState) -> str:
    return state.get("route_decision", "accept")

  def run(
    self,
    prompt: str,
    tone: str = "formal",
    *,
    intent: str = "auto",
    metadata: dict | None = None,
    user_id: str = "default_user",
  ) -> dict[str, Any]:
    initial: EmailState = {
      "raw_prompt": prompt,
      "tone": tone,
      "intent_override": intent,
      "metadata": metadata or {},
      "user_id": user_id,
      "errors": [],
      "retry_count": 0,
    }
    return dict(self.graph.invoke(initial))


_workflow: EmailWorkflow | None = None


def get_workflow() -> EmailWorkflow:
  global _workflow
  if _workflow is None:
    _workflow = EmailWorkflow()
  return _workflow


def generate_email(
  prompt: str,
  tone: str = "formal",
  *,
  intent: str = "auto",
  metadata: dict | None = None,
  user_id: str = "default_user",
) -> dict[str, Any]:
  return get_workflow().run(
    prompt,
    tone,
    intent=intent,
    metadata=metadata,
    user_id=user_id,
  )
