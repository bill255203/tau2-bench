"""Data models for online verifier decisions and traces."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


class VerifierDecision(str, Enum):
    """Action the orchestrator should take for an agent proposal."""

    PASS = "pass"
    REVISE = "revise"
    BLOCK = "block"


class VerifierCheck(BaseModel):
    """One evidence-backed check performed before producing a verdict."""

    claim: str
    result: Literal["supported", "contradicted", "inconclusive"]
    evidence: Optional[str] = None


class VerifierVerdict(BaseModel):
    """Structured verifier response for one proposed agent output."""

    decision: VerifierDecision
    reason: str
    revision_instruction: Optional[str] = None
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    checks_performed: list[VerifierCheck] = Field(default_factory=list)
    violated_rule: Optional[str] = None
    unmet_goals: list[str] = Field(default_factory=list)
    risk_level: Optional[Literal["low", "high"]] = None


class VerifierRecord(BaseModel):
    """Trace entry for one verifier invocation."""

    proposal_index: int
    history_length: int
    proposed_message: dict
    verdict: VerifierVerdict
    revision_attempt: int = 0
    normalization: Optional[dict] = None
    fallback_message: Optional[dict] = None
    enforcement: Optional[
        Literal[
            "llm_pass",
            "non_write_bypass",
            "non_write_tool_bypass",
            "fail_open_non_write",
            "fail_open_text",
            "fail_open_read_recovery",
            "fail_closed",
            "fail_closed_write",
            "fail_closed_unknown_tool",
            "fail_closed_high_risk_text",
            "safe_fallback_high_risk_text",
        ]
    ] = None
