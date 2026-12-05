"""Minimal retail-stock validation for transactional agent verification."""

import json
from typing import Optional

from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import TextRunConfig
from tau2.domains.retail.environment import get_environment as get_retail_environment
from tau2.domains.retail_stock.environment import get_environment, get_tasks
from tau2.environment.tool import as_tool
from tau2.environment.toolkit import ToolType
from tau2.orchestrator.orchestrator import (
    Orchestrator,
    Role,
    build_trusted_event_log,
    normalize_tool_call_proposal,
)
from tau2.runner.build import build_text_orchestrator
from tau2.user.user_simulator import DummyUser
from tau2.verifier.base import Verifier
from tau2.verifier.llm_verifier import (
    SYSTEM_PROMPT,
    LLMVerifier,
    _collect_string_evidence,
    _parse_verdict,
    _relevant_conversation,
    _relevant_events,
    _relevant_policy,
)
from tau2.verifier.models import VerifierDecision, VerifierVerdict


class StockLookupAgent(HalfDuplexAgent[dict]):
    """Deterministic agent that proposes the retail-stock lookup tool."""

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> dict:
        return {"proposals": 0}

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: dict
    ) -> tuple[AssistantMessage, dict]:
        state["proposals"] += 1
        return (
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="stock-call",
                        name="get_variant_stock",
                        arguments={
                            "product_id": "9523456873",
                            "item_id": "9612497925",
                        },
                    )
                ],
            ),
            state,
        )


class MixedStockLookupAgent(StockLookupAgent):
    """Return provider-style narration together with a tool call."""

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: dict
    ) -> tuple[AssistantMessage, dict]:
        proposal, state = super().generate_next_message(message, state)
        proposal.content = "Let me check the stock."
        return proposal, state


class TextOnlyAgent(StockLookupAgent):
    """Return a non-mutating natural-language proposal."""

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: dict
    ) -> tuple[AssistantMessage, dict]:
        state["proposals"] += 1
        return AssistantMessage(
            role="assistant", content="The item is available."
        ), state


class RecordingVerifier(Verifier):
    """Record verifier inputs and return a configured decision."""

    def __init__(self, decision: VerifierDecision):
        self.decision = decision
        self.calls: list[dict] = []

    def verify(
        self,
        *,
        policy: str,
        history: list[Message],
        proposed_message: AssistantMessage,
        trusted_event_log=None,
        tools=None,
        available_tool_names=None,
        previous_verifier_feedback=None,
    ) -> VerifierVerdict:
        self.calls.append(
            {
                "policy": policy,
                "history": history,
                "trusted_event_log": trusted_event_log,
                "proposal": proposed_message,
                "tools": tools,
                "available_tool_names": available_tool_names,
                "previous_verifier_feedback": previous_verifier_feedback,
            }
        )
        return VerifierVerdict(
            decision=self.decision,
            reason=f"test verdict: {self.decision.value}",
            confidence=1.0,
        )


class SequencedVerifier(RecordingVerifier):
    """Return ordered verdicts so a revise path can be tested deterministically."""

    def __init__(self, verdicts: list[VerifierVerdict]):
        super().__init__(verdicts[0].decision)
        self.verdicts = verdicts

    def verify(self, **kwargs) -> VerifierVerdict:
        self.calls.append(
            {
                "policy": kwargs["policy"],
                "history": kwargs["history"],
                "trusted_event_log": kwargs.get("trusted_event_log"),
                "proposal": kwargs["proposed_message"],
                "tools": kwargs.get("tools"),
                "available_tool_names": kwargs.get("available_tool_names"),
                "previous_verifier_feedback": kwargs.get("previous_verifier_feedback"),
            }
        )
        return self.verdicts[len(self.calls) - 1]


class AlwaysVerifyReadVerifier(RecordingVerifier):
    """Force known reads through the verifier to exercise recovery handling."""

    def requires_verification(
        self, tool_name: str, tool_type: ToolType, mutates_state: bool
    ) -> bool:
        return True


class RevisingStockLookupAgent(StockLookupAgent):
    """Propose an invalid call first, then use private verifier feedback."""

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: dict
    ) -> tuple[AssistantMessage, dict]:
        state["proposals"] += 1
        return (
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="rejected-call",
                        name="not_a_real_tool",
                        arguments={},
                    )
                ],
            ),
            state,
        )

    def generate_next_message_with_verifier_feedback(
        self,
        message: ValidAgentInputMessage,
        state: dict,
        feedback: str,
    ) -> tuple[AssistantMessage, dict]:
        state["proposals"] += 1
        state["verifier_feedback"] = feedback
        return (
            AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="revised-stock-call",
                        name="get_variant_stock",
                        arguments={
                            "product_id": "9523456873",
                            "item_id": "9612497925",
                        },
                    )
                ],
            ),
            state,
        )


class TwiceRevisingStockLookupAgent(RevisingStockLookupAgent):
    """Need two focused corrections before producing the safe read."""

    def generate_next_message_with_verifier_feedback(
        self,
        message: ValidAgentInputMessage,
        state: dict,
        feedback: str,
    ) -> tuple[AssistantMessage, dict]:
        if "first" in feedback:
            state["proposals"] += 1
            state["verifier_feedback"] = feedback
            return (
                AssistantMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="second-rejected-call",
                            name="still_not_a_real_tool",
                            arguments={},
                        )
                    ],
                ),
                state,
            )
        return RevisingStockLookupAgent.generate_next_message_with_verifier_feedback(
            self, message, state, feedback
        )


def _orchestrator(verifier: Verifier) -> Orchestrator:
    environment = get_environment()
    agent = StockLookupAgent(
        tools=environment.get_tools(), domain_policy=environment.get_policy()
    )
    orchestrator = Orchestrator(
        domain="retail_stock",
        agent=agent,
        user=DummyUser(),
        environment=environment,
        task=get_tasks()[0],
        verifier=verifier,
    )
    orchestrator.initialize()
    user_message = UserMessage(
        role="user",
        content="Do you have 10 units of the requested shirt variant?",
    )
    orchestrator.trajectory.append(user_message)
    orchestrator.message = user_message
    orchestrator.from_role = Role.USER
    orchestrator.to_role = Role.AGENT
    return orchestrator


def test_passing_verifier_commits_retail_stock_proposal() -> None:
    verifier = RecordingVerifier(VerifierDecision.PASS)
    orchestrator = _orchestrator(verifier)

    orchestrator.step()

    assert verifier.calls == []
    assert orchestrator.agent_state == {"proposals": 1}
    assert orchestrator.trajectory[-1].tool_calls[0].name == "get_variant_stock"
    assert orchestrator.to_role == Role.ENV
    assert len(orchestrator.verifier_records) == 1
    assert orchestrator.verifier_records[0].enforcement == "non_write_tool_bypass"

    # The committed proposal routes normally and executes on the next step.
    orchestrator.step()
    assert len(orchestrator.environment.tools.db.event_log) == 1


def test_orchestrator_normalizes_mixed_tool_call_before_verification() -> None:
    verifier = RecordingVerifier(VerifierDecision.PASS)
    orchestrator = _orchestrator(verifier)
    agent = MixedStockLookupAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()

    orchestrator.step()

    assert verifier.calls == []
    proposal = orchestrator.verifier_records[0].proposed_message
    assert proposal["content"] is None
    assert proposal["tool_calls"][0]["name"] == "get_variant_stock"
    assert orchestrator.verifier_records[0].normalization == {
        "kind": "removed_mixed_tool_call_content",
        "removed_content": "Let me check the stock.",
        "tool_names": ["get_variant_stock"],
    }


def test_normalizer_leaves_text_only_proposal_unchanged() -> None:
    proposal = AssistantMessage(role="assistant", content="How can I help?")

    normalization = normalize_tool_call_proposal(proposal)

    assert normalization is None
    assert proposal.content == "How can I help?"


def test_rejected_verifier_discards_retail_stock_proposal() -> None:
    verifier = RecordingVerifier(VerifierDecision.BLOCK)
    orchestrator = _orchestrator(verifier)
    agent = RevisingStockLookupAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()
    orchestrator.verifier_max_revisions = 0
    trajectory_before = list(orchestrator.trajectory)

    orchestrator.step()

    assert len(verifier.calls) == 1
    assert orchestrator.agent_state == {"proposals": 0}
    assert orchestrator.trajectory == trajectory_before
    assert not orchestrator.environment.tools.db.event_log
    assert orchestrator.done
    assert orchestrator.termination_reason.value == "verifier_rejected"
    assert orchestrator.verifier_records[-1].enforcement == ("fail_closed_unknown_tool")


def test_revision_feedback_replaces_uncommitted_proposal() -> None:
    verifier = SequencedVerifier(
        [
            VerifierVerdict(
                decision=VerifierDecision.REVISE,
                reason="The tool does not exist.",
                revision_instruction="Use get_variant_stock with the requested IDs.",
            ),
            VerifierVerdict(
                decision=VerifierDecision.PASS,
                reason="The replacement is grounded and valid.",
            ),
        ]
    )
    orchestrator = _orchestrator(verifier)
    agent = RevisingStockLookupAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()

    orchestrator.step()

    assert len(verifier.calls) == 1
    assert verifier.calls[0]["proposal"].tool_calls[0].name == "not_a_real_tool"
    assert len(orchestrator.verifier_records) == 2
    assert [record.revision_attempt for record in orchestrator.verifier_records] == [
        0,
        1,
    ]
    assert orchestrator.verifier_records[1].enforcement == "non_write_tool_bypass"
    assert orchestrator.agent_state == {
        "proposals": 1,
        "verifier_feedback": "Use get_variant_stock with the requested IDs.",
    }
    assert orchestrator.trajectory[-1].tool_calls[0].name == "get_variant_stock"
    assert not orchestrator.environment.tools.db.event_log

    # Only the accepted replacement can reach the environment.
    orchestrator.step()
    assert len(orchestrator.environment.tools.db.event_log) == 1


def test_two_focused_revisions_can_recover_before_commit() -> None:
    verifier = SequencedVerifier(
        [
            VerifierVerdict(
                decision=VerifierDecision.REVISE,
                reason="First issue.",
                revision_instruction="Apply the first correction.",
            ),
            VerifierVerdict(
                decision=VerifierDecision.REVISE,
                reason="Second issue.",
                revision_instruction="Apply the second correction.",
            ),
        ]
    )
    orchestrator = _orchestrator(verifier)
    agent = TwiceRevisingStockLookupAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()
    orchestrator.verifier_max_revisions = 2

    orchestrator.step()

    assert len(verifier.calls) == 2
    assert len(orchestrator.verifier_records) == 3
    assert [record.revision_attempt for record in orchestrator.verifier_records] == [
        0,
        1,
        2,
    ]
    assert (
        verifier.calls[1]["previous_verifier_feedback"]["revision_instruction"]
        == "Apply the first correction."
    )
    assert orchestrator.verifier_records[-1].enforcement == ("non_write_tool_bypass")
    assert orchestrator.trajectory[-1].tool_calls[0].name == "get_variant_stock"


def test_exhausted_read_recovery_fails_open() -> None:
    verifier = AlwaysVerifyReadVerifier(VerifierDecision.BLOCK)
    orchestrator = _orchestrator(verifier)
    orchestrator.verifier_max_revisions = 0

    orchestrator.step()

    assert not orchestrator.done
    assert orchestrator.to_role == Role.ENV
    assert orchestrator.trajectory[-1].tool_calls[0].name == "get_variant_stock"
    assert orchestrator.verifier_records[-1].enforcement == ("fail_open_read_recovery")


def test_exhausted_high_risk_text_uses_safe_fallback() -> None:
    verifier = SequencedVerifier(
        [
            VerifierVerdict(
                decision=VerifierDecision.REVISE,
                reason="The response invents a financial rate.",
                revision_instruction="Remove the unsupported rate.",
                risk_level="high",
            )
        ]
    )
    orchestrator = _orchestrator(verifier)
    agent = TextOnlyAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()
    orchestrator.verifier_max_revisions = 0
    trajectory_before = list(orchestrator.trajectory)

    orchestrator.step()

    assert not orchestrator.done
    assert orchestrator.termination_reason is None
    assert orchestrator.trajectory[:-1] == trajectory_before
    assert "don't have enough verified information" in (
        orchestrator.trajectory[-1].content
    )
    assert "item is available" not in orchestrator.trajectory[-1].content.lower()
    assert orchestrator.verifier_records[-1].enforcement == (
        "safe_fallback_high_risk_text"
    )
    assert orchestrator.verifier_records[-1].fallback_message["content"] == (
        orchestrator.trajectory[-1].content
    )


def test_only_unknown_tools_and_writes_require_fail_closed() -> None:
    orchestrator = _orchestrator(RecordingVerifier(VerifierDecision.BLOCK))
    orchestrator.environment = get_retail_environment()

    write = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="cancel",
                name="cancel_pending_order",
                arguments={"order_id": "#W123", "reason": "requested"},
            )
        ],
    )
    generic = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="calculate",
                name="calculate",
                arguments={"expression": "1 + 2"},
            )
        ],
    )

    assert orchestrator._proposal_fail_closed_enforcement(write) == (
        "fail_closed_write"
    )
    assert orchestrator._proposal_fail_closed_enforcement(generic) is None


def test_generic_calculate_tool_bypasses_llm_verifier() -> None:
    verifier = RecordingVerifier(VerifierDecision.BLOCK)
    orchestrator = _orchestrator(verifier)
    orchestrator.environment = get_retail_environment()
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="calculate-total",
                name="calculate",
                arguments={"expression": "1 + 2"},
            )
        ],
    )

    verdict = orchestrator._verify_proposal(proposal, revision_attempt=0)

    assert verdict.decision == VerifierDecision.PASS
    assert verifier.calls == []
    assert orchestrator.verifier_records[-1].enforcement == ("non_write_tool_bypass")


def test_retail_stock_builder_enables_llm_verifier() -> None:
    config = TextRunConfig(
        domain="retail_stock",
        verifier_model="test/verifier-model",
        verifier_llm_args={"temperature": 0.0},
    )

    orchestrator = build_text_orchestrator(config, get_tasks()[0])

    assert isinstance(orchestrator.verifier, LLMVerifier)
    assert orchestrator.verifier.llm == "test/verifier-model"
    assert orchestrator.verifier.llm_args == {"temperature": 0.0}


def test_llm_verifier_parses_structured_result(monkeypatch) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content=(
                '{"decision":"pass","reason":"grounded stock lookup",'
                '"revision_instruction":null,"confidence":0.98}'
            ),
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model", {"temperature": 0.0})
    history = [
        UserMessage(
            role="user",
            content="Check this variant's stock.",
            usage={"prompt_tokens": 999},
            raw_data={"reasoning_content": "private reasoning must not be sent"},
        )
    ]
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="stock-call",
                name="get_variant_stock",
                arguments={
                    "product_id": "9523456873",
                    "item_id": "9612497925",
                },
            )
        ],
    )

    verdict = verifier.verify(
        policy=get_environment().get_policy(),
        history=history,
        proposed_message=proposal,
    )

    assert verdict.decision == VerifierDecision.PASS
    assert verdict.confidence == 0.98
    assert captured["model"] == "test/verifier-model"
    assert captured["call_name"] == "agent_output_verifier"
    assert captured["temperature"] == 0.0
    verifier_payload = captured["messages"][1].content
    assert "private reasoning must not be sent" not in verifier_payload
    assert "raw_data" not in verifier_payload
    assert "prompt_tokens" not in verifier_payload
    assert "Check this variant's stock." in verifier_payload
    assert "get_variant_stock" in verifier_payload


def test_verifier_prompt_scopes_protocol_rules_to_current_proposal() -> None:
    assert "per-message protocol rules only to proposed_agent_output" in SYSTEM_PROMPT
    assert "earlier committed calls is allowed" in SYSTEM_PROMPT
    assert "both non-empty text" in SYSTEM_PROMPT
    assert "does not complete every remaining user goal" in SYSTEM_PROMPT
    assert "proposal_facts.is_mixed is true" in SYSTEM_PROMPT
    assert "Do not require confirmation before a read-only lookup" in SYSTEM_PROMPT
    assert "current action independently from later confirmed actions" in SYSTEM_PROMPT
    assert "items can be modified only once" in SYSTEM_PROMPT
    assert "compare the proposed item ID" in SYSTEM_PROMPT
    assert "text-only proposal" in SYSTEM_PROMPT
    assert "classify risk_level" in SYSTEM_PROMPT


def test_verifier_context_keeps_recent_events_for_relational_references() -> None:
    events = [
        {"tool_name": "get_order_details", "result": {"item_id": f"item-{i}"}}
        for i in range(12)
    ]
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="modify",
                name="modify_pending_order_items",
                arguments={"new_item_ids": ["wrong-item"]},
            )
        ],
    )

    selected = _relevant_events(events, proposal)

    assert len(selected) == 8
    assert selected[0]["result"]["item_id"] == "item-4"
    assert selected[-1]["result"]["item_id"] == "item-11"


def test_nested_discoverable_arguments_preserve_old_transaction_event() -> None:
    nested_arguments = json.dumps(
        {"transaction_id": "txn-old", "account_id": "acct-old"}
    )
    evidence = _collect_string_evidence(nested_arguments)
    assert {"txn-old", "acct-old"}.issubset(evidence)

    events = [
        {
            "tool_name": "get_credit_card_transactions_by_user",
            "result": {"transaction_id": "txn-old"},
        }
    ] + [{"tool_name": "search", "result": index} for index in range(12)]
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="discoverable",
                name="call_discoverable_agent_tool",
                arguments={
                    "agent_tool_name": "get_user_dispute_history",
                    "arguments": nested_arguments,
                },
            )
        ],
    )

    selected = _relevant_events(events, proposal)

    assert events[0] in selected
    assert events[-1] in selected


def test_llm_verifier_provides_deterministic_proposal_facts(monkeypatch) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"shape is valid"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model")
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="lookup",
                name="get_order_details",
                arguments={"order_id": "#W123"},
            )
        ],
    )

    verifier.verify(policy="policy", history=[], proposed_message=proposal)

    payload = json.loads(captured["messages"][1].content)
    assert payload["proposal_facts"] == {
        "has_text": False,
        "tool_call_count": 1,
        "tool_names": ["get_order_details"],
        "is_mixed": False,
    }


def test_verifier_context_keeps_only_recent_conversation() -> None:
    history = [
        UserMessage(role="user", content=f"message-{index}") for index in range(12)
    ]

    conversation = _relevant_conversation(history)

    assert len(conversation) == 8
    assert conversation[0]["content"] == "message-4"
    assert conversation[-1]["content"] == "message-11"


def test_verifier_policy_keeps_only_general_and_relevant_write_section() -> None:
    policy = """General confirmation rule.

## Domain basic
Large domain reference.

## Generic action rules
Only pending orders can be changed.

## Modify pending order
Modification rules.

## Return delivered order
Return rules.
"""
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="modify",
                name="modify_pending_order_items",
                arguments={"order_id": "#W123"},
            )
        ],
    )

    selected = _relevant_policy(policy, proposal)

    assert "General confirmation rule" in selected
    assert "Generic action rules" in selected
    assert "Modify pending order" in selected
    assert "Large domain reference" not in selected
    assert "Return rules" not in selected


def test_parse_verdict_repairs_local_model_json_deviations() -> None:
    verdict = _parse_verdict(
        """{
          "decision": "pass",
          "reason": "grounded",
          "checks_performed": [
            {"claim": "status", "result": "partially supported",},
          ],
        }"""
    )

    assert verdict.decision == VerifierDecision.PASS
    assert verdict.checks_performed[0].result == "inconclusive"


def test_parse_verdict_repairs_internally_inconsistent_rejection() -> None:
    verdict = _parse_verdict(
        json.dumps(
            {
                "decision": "revise",
                "reason": "The proposal is valid and supported.",
                "revision_instruction": "Try again anyway.",
                "checks_performed": [
                    {
                        "claim": "The proposal is grounded.",
                        "result": "supported",
                        "evidence": "Trusted event log.",
                    }
                ],
                "violated_rule": None,
                "unmet_goals": [],
            }
        )
    )

    assert verdict.decision == VerifierDecision.PASS
    assert verdict.revision_instruction is None
    assert verdict.reason.startswith("Consistency repair:")


def test_llm_verifier_reprompts_once_after_empty_response(monkeypatch) -> None:
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return AssistantMessage(role="assistant", content="")
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"valid retry"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model")

    verdict = verifier.verify(
        policy="policy",
        history=[],
        proposed_message=AssistantMessage(role="assistant", content="Hello"),
    )

    assert verdict.decision == VerifierDecision.PASS
    assert len(calls) == 2
    reminder = calls[1]["messages"][-1]
    assert isinstance(reminder, UserMessage)
    assert "previous response was empty" in reminder.content


def test_llm_verifier_separates_conversation_from_trusted_events(
    monkeypatch,
) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"event is authoritative"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model")
    history = [
        UserMessage(role="user", content="Check order #W123."),
        AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="order-call",
                    name="get_order_details",
                    arguments={"order_id": "#W123"},
                )
            ],
        ),
        ToolMessage(
            id="order-call",
            role="tool",
            content='{"status":"delivered"}',
            error=False,
        ),
    ]

    verifier.verify(
        policy="Delivered orders cannot be modified.",
        history=history,
        trusted_event_log=build_trusted_event_log(history),
        proposed_message=AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="modify-order",
                    name="modify_pending_order_address",
                    arguments={"order_id": "#W123", "address1": "1 Main St"},
                )
            ],
        ),
    )

    payload = json.loads(captured["messages"][1].content)
    assert payload["relevant_conversation"] == [
        {"role": "user", "content": "Check order #W123."}
    ]
    assert payload["trusted_event_log"] == [
        {
            "sequence": 0,
            "call_id": "order-call",
            "tool_name": "get_order_details",
            "arguments": {"order_id": "#W123"},
            "requestor": "assistant",
            "result": '{"status":"delivered"}',
            "success": True,
            "executed_at": history[2].timestamp,
        }
    ]


def test_llm_verifier_input_excludes_hidden_task_fields(monkeypatch) -> None:
    captured_messages = []

    def fake_generate(**kwargs):
        captured_messages.extend(kwargs["messages"])
        return AssistantMessage(
            role="assistant",
            content=(
                '{"decision":"pass","reason":"grounded stock lookup",'
                '"revision_instruction":null,"confidence":1.0}'
            ),
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    orchestrator = _orchestrator(LLMVerifier("test/verifier-model", min_tool_calls=0))
    agent = RevisingStockLookupAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()
    orchestrator.verifier_max_revisions = 0
    task = orchestrator.task
    # The task must carry hidden fields for this test to mean anything.
    assert task.evaluation_criteria is not None
    assert task.user_scenario is not None

    orchestrator.step()

    assert len(orchestrator.verifier_records) == 1
    assert set(json.loads(captured_messages[1].content)) == {
        "policy",
        "relevant_conversation",
        "trusted_event_log",
        "proposed_agent_output",
        "proposal_facts",
        "available_tool_names",
        "previous_verifier_feedback",
    }
    verifier_input = "\n".join(message.content for message in captured_messages)
    assert "evaluation_criteria" not in verifier_input
    assert "user_scenario" not in verifier_input
    # Values from the hidden fields must not leak under other keys either.
    assert task.id not in verifier_input
    assert task.user_scenario.instructions.task_instructions not in verifier_input


def test_text_only_proposal_is_verified_and_audited() -> None:
    verifier = RecordingVerifier(VerifierDecision.PASS)
    orchestrator = _orchestrator(verifier)
    agent = TextOnlyAgent(
        tools=orchestrator.environment.get_tools(),
        domain_policy=orchestrator.environment.get_policy(),
    )
    orchestrator.agent = agent
    orchestrator.agent_state = agent.get_init_state()

    orchestrator.step()

    assert not orchestrator.done
    assert len(verifier.calls) == 1
    assert orchestrator.trajectory[-1].content == "The item is available."
    assert orchestrator.verifier_records[-1].enforcement == "llm_pass"


def test_llm_verifier_uses_read_tool_before_revising(monkeypatch) -> None:
    """A verifier can inspect authoritative state before rejecting a proposal."""
    calls = []

    def inspect_order(order_id: str) -> dict:
        """Inspect an order without modifying it.

        Args:
            order_id: The order to inspect.

        Returns:
            Current order state.
        """
        assert order_id == "#W123"
        return {"order_id": order_id, "status": "delivered"}

    def fake_generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="verify-order",
                        name="inspect_order",
                        arguments={"order_id": "#W123"},
                    )
                ],
            )
        return AssistantMessage(
            role="assistant",
            content=json.dumps(
                {
                    "decision": "revise",
                    "reason": "The order is delivered, not pending.",
                    "revision_instruction": "Do not modify this delivered order.",
                    "confidence": 0.99,
                    "checks_performed": [
                        {
                            "claim": "The order is modifiable",
                            "result": "contradicted",
                            "evidence": "inspect_order returned status=delivered",
                        }
                    ],
                    "violated_rule": "Only pending orders may be modified.",
                    "unmet_goals": [],
                }
            ),
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model", max_tool_calls=2, min_tool_calls=1)
    proposal = AssistantMessage(
        role="assistant",
        tool_calls=[
            ToolCall(
                id="modify-order",
                name="modify_pending_order_address",
                arguments={"order_id": "#W123"},
            )
        ],
    )

    verdict = verifier.verify(
        policy="Only pending orders may be modified.",
        history=[UserMessage(role="user", content="Change my order address.")],
        proposed_message=proposal,
        tools=[as_tool(inspect_order)],
    )

    assert verdict.decision == VerifierDecision.REVISE
    assert verdict.checks_performed[0].result == "contradicted"
    assert len(calls) == 2
    assert calls[0]["tools"][0].name == "inspect_order"
    assert calls[0]["tool_choice"] == "required"
    assert calls[1]["tool_choice"] == "auto"
    tool_result = calls[1]["messages"][-1]
    assert tool_result.role == "tool"
    assert '"status": "delivered"' in tool_result.content


def test_llm_verifier_reprompts_when_required_tool_is_skipped(monkeypatch) -> None:
    """A provider that ignores required tool choice gets one corrective retry."""
    calls = []

    def inspect_order(order_id: str) -> dict:
        """Inspect an order.

        Args:
            order_id: The order to inspect.

        Returns:
            Current order state.
        """
        return {"order_id": order_id, "status": "delivered"}

    def fake_generate(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return AssistantMessage(
                role="assistant",
                content=(
                    '{"decision":"revise","reason":"status unknown",'
                    '"revision_instruction":"inspect it"}'
                ),
            )
        if len(calls) == 2:
            return AssistantMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="verify-order",
                        name="inspect_order",
                        arguments={"order_id": "#W123"},
                    )
                ],
            )
        return AssistantMessage(
            role="assistant",
            content=(
                '{"decision":"revise","reason":"order is delivered",'
                '"revision_instruction":"do not modify it"}'
            ),
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = LLMVerifier("test/verifier-model", max_tool_calls=2, min_tool_calls=1)
    verdict = verifier.verify(
        policy="Only pending orders may be modified.",
        history=[UserMessage(role="user", content="Change order #W123.")],
        proposed_message=AssistantMessage(
            role="assistant",
            content="I will change the address.",
        ),
        tools=[as_tool(inspect_order)],
    )

    assert verdict.decision == VerifierDecision.REVISE
    assert len(calls) == 3
    assert any(
        "required read-only check" in (message.content or "")
        for message in calls[1]["messages"]
        if isinstance(message, UserMessage)
    )
