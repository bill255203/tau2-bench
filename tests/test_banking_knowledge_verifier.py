"""Unit tests for the banking-knowledge post-verifier specialization."""

import json

from tau2.data_model.message import AssistantMessage, ToolCall, UserMessage
from tau2.environment.toolkit import ToolType
from tau2.verifier.banking_knowledge_verifier import (
    BANKING_SYSTEM_PROMPT,
    BankingKnowledgeVerifier,
)
from tau2.verifier.models import VerifierDecision


def test_banking_prompt_requires_independent_identity_evidence() -> None:
    assert "independently provide two values" in BANKING_SYSTEM_PROMPT
    assert (
        "log_verification does not validate its own arguments" in BANKING_SYSTEM_PROMPT
    )
    assert "caller then repeats it" in BANKING_SYSTEM_PROMPT
    assert "immediate human transfer" in BANKING_SYSTEM_PROMPT
    assert "may still be requested and used as a lookup key" in BANKING_SYSTEM_PROMPT
    assert "Never force identity" in BANKING_SYSTEM_PROMPT
    assert "contradicted claim" in BANKING_SYSTEM_PROMPT
    assert "MUST NOT name or recommend a tool absent" in BANKING_SYSTEM_PROMPT
    assert "necessary refresh rather than a redundant call" in BANKING_SYSTEM_PROMPT
    assert "previous_verifier_feedback" in BANKING_SYSTEM_PROMPT
    assert "exactly one primary blocking issue" in BANKING_SYSTEM_PROMPT
    assert "fabricated banking rates" in BANKING_SYSTEM_PROMPT


def test_banking_verifier_checks_private_reads_but_not_document_search() -> None:
    verifier = BankingKnowledgeVerifier("test/verifier")

    assert verifier.requires_verification(
        "get_user_information_by_name", ToolType.READ, False
    )
    assert not verifier.requires_verification("KB_search", ToolType.READ, False)
    assert not verifier.requires_verification(
        "transfer_to_human_agents", ToolType.GENERIC, False
    )
    assert verifier.requires_verification(
        "unlock_discoverable_agent_tool", ToolType.GENERIC, True
    )


def test_banking_verifier_uses_specialized_prompt(monkeypatch) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"two matches are supported"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    verifier = BankingKnowledgeVerifier("test/verifier")
    verdict = verifier.verify(
        policy="Verify customers before changing private records.",
        history=[UserMessage(role="user", content="My email and phone are ...")],
        proposed_message=AssistantMessage(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="verify",
                    name="log_verification",
                    arguments={"user_id": "customer-1"},
                )
            ],
        ),
        available_tool_names=[
            "get_user_information_by_name",
            "log_verification",
        ],
        previous_verifier_feedback={
            "decision": "revise",
            "revision_instruction": "Use the available lookup.",
        },
    )

    assert verdict.decision == VerifierDecision.PASS
    assert captured["messages"][0].content == BANKING_SYSTEM_PROMPT
    payload = json.loads(captured["messages"][1].content)
    assert payload["available_tool_names"] == [
        "get_user_information_by_name",
        "log_verification",
    ]
    assert payload["previous_verifier_feedback"]["decision"] == "revise"


def test_banking_context_keeps_old_identity_events(monkeypatch) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"evidence retained"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    events = [
        {
            "tool_name": "get_user_information_by_name",
            "result": {"user_id": "customer-1"},
        }
    ] + [{"tool_name": "search", "result": index} for index in range(12)]

    BankingKnowledgeVerifier("test/verifier").verify(
        policy="policy",
        history=[],
        trusted_event_log=events,
        proposed_message=AssistantMessage(role="assistant", content="Done."),
    )

    payload = json.loads(captured["messages"][1].content)
    assert payload["trusted_event_log"][0]["tool_name"] == (
        "get_user_information_by_name"
    )


def test_banking_context_keeps_old_account_transaction_and_dispute_events(
    monkeypatch,
) -> None:
    captured = {}

    def fake_generate(**kwargs):
        captured.update(kwargs)
        return AssistantMessage(
            role="assistant",
            content='{"decision":"pass","reason":"evidence retained"}',
        )

    monkeypatch.setattr("tau2.verifier.llm_verifier.generate", fake_generate)
    account_event = {
        "tool_name": "get_credit_card_accounts_by_user",
        "result": {"account_id": "acct-old"},
    }
    transaction_event = {
        "tool_name": "get_credit_card_transactions_by_user",
        "result": {"transaction_id": "txn-old"},
    }
    dispute_event = {
        "tool_name": "call_discoverable_agent_tool",
        "arguments": {
            "agent_tool_name": "get_user_dispute_history",
            "arguments": '{"transaction_id":"txn-old"}',
        },
        "result": {"status": "open"},
    }
    events = [account_event, transaction_event, dispute_event] + [
        {"tool_name": "KB_search", "result": index} for index in range(12)
    ]

    BankingKnowledgeVerifier("test/verifier").verify(
        policy="policy",
        history=[],
        trusted_event_log=events,
        proposed_message=AssistantMessage(role="assistant", content="Done."),
    )

    payload = json.loads(captured["messages"][1].content)
    selected = payload["trusted_event_log"]
    assert account_event in selected
    assert transaction_event in selected
    assert dispute_event in selected
