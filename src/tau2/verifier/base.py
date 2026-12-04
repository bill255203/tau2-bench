"""Verifier protocol for transactional agent-output gating."""

from abc import ABC, abstractmethod

from tau2.data_model.message import AssistantMessage, Message
from tau2.environment.tool import Tool
from tau2.environment.toolkit import ToolType
from tau2.verifier.models import VerifierVerdict


class Verifier(ABC):
    """Validate an uncommitted agent proposal against its conversation context."""

    @abstractmethod
    def verify(
        self,
        *,
        policy: str,
        history: list[Message],
        proposed_message: AssistantMessage,
        trusted_event_log: list[dict] | None = None,
        tools: list[Tool] | None = None,
        available_tool_names: list[str] | None = None,
        previous_verifier_feedback: dict | None = None,
    ) -> VerifierVerdict:
        """Return a verdict without mutating the conversation or environment.

        The verifier gets the domain policy, committed history, an
        orchestrator-built trusted event log, proposal, and optionally isolated
        read-only tools. ``available_tool_names`` is non-executable metadata;
        ``previous_verifier_feedback`` lets a revision remain consistent with
        the immediately preceding verdict. It must not receive the task, whose
        ``evaluation_criteria`` and ``user_scenario`` hold the expected actions
        and the user simulator's hidden instructions.
        """
        raise NotImplementedError

    def requires_verification(
        self,
        tool_name: str,
        tool_type: ToolType,
        mutates_state: bool,
    ) -> bool:
        """Return whether a proposed tool call needs model verification."""
        return tool_type == ToolType.WRITE
