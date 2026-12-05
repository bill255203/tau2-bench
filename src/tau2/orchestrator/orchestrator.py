import json
import time
import uuid
from abc import ABC, abstractmethod
from copy import deepcopy
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Generic, Optional, TypeVar

from loguru import logger

from tau2.agent.base_agent import (
    AgentError,
    HalfDuplexAgent,
    is_valid_agent_history_message,
)
from tau2.agent.llm_agent import LLMSoloAgent
from tau2.agent.pre_verifier import PreVerifierRecord, summarize_records
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.data_model.simulation import SimulationRun, TerminationReason
from tau2.data_model.tasks import EnvFunctionCall, InitializationData, Task
from tau2.environment.environment import Environment, EnvironmentInfo
from tau2.environment.toolkit import ToolType
from tau2.orchestrator.modes import CommunicationMode
from tau2.user.user_simulator import DummyUser, UserSimulator, UserState
from tau2.user.user_simulator_base import (
    HalfDuplexUser,
    UserError,
    is_valid_user_history_message,
)
from tau2.utils.llm_utils import get_cost
from tau2.utils.utils import format_time, get_now
from tau2.verifier.base import Verifier
from tau2.verifier.models import (
    VerifierCheck,
    VerifierDecision,
    VerifierRecord,
    VerifierVerdict,
)

SAFE_HIGH_RISK_TEXT_FALLBACK = (
    "I'm sorry, but I don't have enough verified information to safely confirm "
    "those details. I won't guess or present unsupported terms as fact. I need "
    "to verify the applicable documentation before continuing."
)


def build_trusted_event_log(history: list[Message]) -> list[dict]:
    """Pair committed tool calls with authoritative environment results."""
    events: list[dict] = []
    events_by_id: dict[str, dict] = {}

    for message in history:
        if isinstance(message, (AssistantMessage, UserMessage)):
            for tool_call in message.tool_calls or []:
                event = {
                    "sequence": len(events),
                    "call_id": tool_call.id,
                    "tool_name": tool_call.name,
                    "arguments": tool_call.arguments,
                    "requestor": tool_call.requestor,
                    "result": None,
                    "success": None,
                    "executed_at": None,
                }
                events.append(event)
                events_by_id[tool_call.id] = event

        tool_messages = (
            message.tool_messages
            if isinstance(message, MultiToolMessage)
            else [message]
            if isinstance(message, ToolMessage)
            else []
        )
        for tool_message in tool_messages:
            event = events_by_id.get(tool_message.id)
            if event is None:
                event = {
                    "sequence": len(events),
                    "call_id": tool_message.id,
                    "tool_name": None,
                    "arguments": None,
                    "requestor": tool_message.requestor,
                }
                events.append(event)
                events_by_id[tool_message.id] = event
            event.update(
                {
                    "result": tool_message.content,
                    "success": not tool_message.error,
                    "executed_at": tool_message.timestamp,
                }
            )

    return events


def normalize_tool_call_proposal(message: AssistantMessage) -> Optional[dict]:
    """Remove provider narration from a tool-call proposal and audit the change."""
    if not message.tool_calls or not (message.content or "").strip():
        return None
    normalization = {
        "kind": "removed_mixed_tool_call_content",
        "removed_content": message.content,
        "tool_names": [tool_call.name for tool_call in message.tool_calls],
    }
    message.content = None
    return normalization


class Role(str, Enum):
    AGENT = "agent"
    USER = "user"
    ENV = "env"


DEFAULT_FIRST_AGENT_MESSAGE = AssistantMessage(
    role="assistant", content="Hi! How can I help you today?", cost=0.0
)

# Type variables for generic orchestrators
# Base types for BaseOrchestrator - unbound to allow both half-duplex and full-duplex
BaseAgentT = TypeVar("BaseAgentT")
BaseUserT = TypeVar("BaseUserT")
TrajectoryItemT = TypeVar(
    "TrajectoryItemT"
)  # Message for half-duplex, Tick for full-duplex

# Half-duplex specific types for Orchestrator
AgentT = TypeVar("AgentT", bound=HalfDuplexAgent)
UserT = TypeVar("UserT", bound=HalfDuplexUser)


class BaseOrchestrator(ABC, Generic[BaseAgentT, BaseUserT, TrajectoryItemT]):
    """
    Abstract base class for orchestrators.

    Provides the common infrastructure for managing simulations between Agent, User,
    and Environment. Subclasses implement specific communication patterns:
    - Orchestrator: Half-duplex (turn-based) communication, trajectory of Messages
    - FullDuplexOrchestrator: Full-duplex (streaming) communication, trajectory of Ticks

    Type Parameters:
        BaseAgentT: The agent type
        BaseUserT: The user type
        TrajectoryItemT: The trajectory item type (Message for half-duplex, Tick for full-duplex)

    Shared Responsibilities:
        - Environment initialization and tool execution
        - Termination tracking (max steps, max errors, done state)
        - Trajectory management
        - Simulation run lifecycle (initialize, step loop, finalize)

    Subclass Responsibilities:
        - Communication-specific initialization
        - Step implementation for their communication pattern
        - Mode-specific termination checks
    """

    def __init__(
        self,
        domain: str,
        agent: BaseAgentT,
        user: BaseUserT,
        environment: Environment,
        task: Task,
        max_steps: int = 100,
        max_errors: int = 10,
        seed: Optional[int] = None,
        simulation_id: Optional[str] = None,
        timeout: Optional[float] = None,
    ):
        """
        Initialize the base orchestrator.

        Args:
            domain: The domain name of the simulation (e.g., 'airline', 'retail', 'telecom').
            agent: The agent instance.
            user: The user instance.
            environment: The environment instance that handles tool execution.
            task: The task specification containing initial state, goals, and evaluation criteria.
            max_steps: Maximum number of simulation steps before termination. Defaults to 100.
            max_errors: Maximum number of tool execution errors before termination. Defaults to 10.
            seed: Optional random seed for reproducibility. Defaults to None.
            simulation_id: Optional simulation ID. Defaults to generated UUID.
            timeout: Maximum wallclock time in seconds. None means no timeout.
        """
        self.domain = domain
        self.agent: BaseAgentT = agent
        self.user: BaseUserT = user
        self.environment = environment
        self.task = task
        self.seed = seed
        self.simulation_id = simulation_id or str(uuid.uuid4())

        # State tracking
        self.agent_state: Optional[Any] = None
        self.user_state: Optional[UserState] = None

        # Termination tracking
        self.max_steps: int = max_steps
        self.max_errors: int = max_errors
        self.timeout: Optional[float] = timeout
        self.step_count: int = 0
        self.done: bool = False
        self.termination_reason: Optional[TerminationReason] = None
        self.num_errors: int = 0
        self._run_start_time: Optional[str] = None
        self._run_start_perf: Optional[float] = None

    @abstractmethod
    def initialize(self) -> None:
        """
        Initialize the orchestrator for simulation.

        Subclasses must implement mode-specific initialization:
        - Set up environment state
        - Initialize agent and user states
        - Set up initial messages/chunks
        """
        pass

    @abstractmethod
    def step(self) -> None:
        """
        Perform one step of the simulation.

        Subclasses implement their communication pattern:
        - Half-duplex: Turn-based message passing
        - Full-duplex: Simultaneous chunk generation
        """
        pass

    @abstractmethod
    def get_trajectory(self) -> list[TrajectoryItemT]:
        """
        Get the trajectory of the simulation.

        Returns:
            List of trajectory items. Type depends on orchestrator mode:
            - Orchestrator (half-duplex): list[Message]
            - FullDuplexOrchestrator: list[Tick]
        """
        pass

    @abstractmethod
    def get_messages(self) -> list[Message]:
        """
        Get all messages from the simulation as a flat list.

        This provides a consistent way to get messages regardless of orchestrator mode.
        For half-duplex, this is the same as get_trajectory().
        For full-duplex, this returns linearized messages from all ticks.

        Returns:
            List of all messages sorted by timestamp with turn_idx assigned.
        """
        pass

    @abstractmethod
    def _validate_mode_compatibility(self) -> None:
        """
        Validate that the agent and user support this communication mode.

        Raises:
            ValueError: If agent or user don't support the required mode.
        """
        pass

    @abstractmethod
    def _check_termination(self) -> None:
        """
        Check for termination conditions specific to this communication mode.

        Sets self.done and self.termination_reason if termination conditions are met.
        """
        pass

    @abstractmethod
    def _finalize(self) -> SimulationRun:
        """
        Finalize the simulation and create the SimulationRun result.

        Called after the simulation loop completes. Should:
        - Send stop signals to agent and user
        - Calculate costs
        - Build and return SimulationRun

        Returns:
            SimulationRun with all simulation data.
        """
        pass

    def _check_timeout(self) -> None:
        if (
            self.timeout is not None
            and self._run_start_perf is not None
            and not self.done
        ):
            elapsed = time.perf_counter() - self._run_start_perf
            if elapsed >= self.timeout:
                self.done = True
                self.termination_reason = TerminationReason.TIMEOUT
                logger.info(
                    f"Simulation timed out after {elapsed:.1f}s (timeout={self.timeout}s)"
                )

    def _cleanup(self) -> None:
        """Best-effort cleanup of agent and user resources.

        Called from the ``finally`` block of :meth:`run` so that WebSocket
        connections, background threads, and other resources are released
        even when ``step()`` raises an unexpected exception.

        On the normal (non-error) path ``_finalize()`` handles cleanup
        as part of building the result, so this method is a no-op.
        """
        try:
            if hasattr(self, "agent") and self.agent is not None:
                self.agent.stop(None, getattr(self, "agent_state", None))
        except Exception as e:
            logger.warning(f"Error during agent cleanup: {e}")

        try:
            if hasattr(self, "user") and self.user is not None:
                self.user.stop(None, getattr(self, "user_state", None))
        except Exception as e:
            logger.warning(f"Error during user cleanup: {e}")

    def run(self) -> SimulationRun:
        """
        Run the simulation.

        Template method that orchestrates the simulation lifecycle:
        1. Initialize the simulation
        2. Step until done
        3. Check termination conditions after each step
        4. Finalize and return results

        Returns:
            SimulationRun: The simulation run with all results.
        """
        self._run_start_time = get_now()
        self._run_start_perf = time.perf_counter()
        self.initialize()

        finalized = False
        try:
            while not self.done:
                self.step()
                self._check_termination()
            result = self._finalize()
            finalized = True
            return result
        finally:
            if not finalized:
                logger.warning(
                    "Simulation loop exited with an exception — "
                    "running emergency cleanup"
                )
                self._cleanup()

    def _initialize_environment(
        self,
        initialization_data: Optional[InitializationData],
        initialization_actions: Optional[list[EnvFunctionCall]],
        message_history: list[Message],
    ) -> None:
        """
        Initialize the environment with the given state.

        Args:
            initialization_data: Optional data to initialize environment state.
            initialization_actions: Optional actions to execute during initialization.
            message_history: Message history for context.
        """
        self.environment.set_state(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )

    def _execute_tool_calls(self, tool_calls: list[ToolCall]) -> list[ToolMessage]:
        """
        Execute tool calls and return results.

        Args:
            tool_calls: List of tool calls to execute.

        Returns:
            List of ToolMessage results from the environment.
        """
        tool_results = []
        for tool_call in tool_calls:
            tool_result = self.environment.get_response(tool_call)
            if tool_result.error:
                self.num_errors += 1
            tool_results.append(tool_result)
        return tool_results

    def _wrap_tool_results(self, tool_results: list[ToolMessage]) -> Message:
        """
        Wrap tool results in appropriate message type.

        Args:
            tool_results: List of tool message results.

        Returns:
            Single ToolMessage if one result, MultiToolMessage if multiple.
        """
        if len(tool_results) > 1:
            return MultiToolMessage(role="tool", tool_messages=tool_results)
        return tool_results[0]

    def _get_environment_info(self) -> EnvironmentInfo:
        """Get the environment info."""
        return self.environment.get_info()


class Orchestrator(BaseOrchestrator[AgentT, UserT, Message]):
    """
    Orchestrator for half-duplex (turn-based) simulation.

    Passes messages between the Agent, User, and Environment in alternating turns.

    Communication Protocol:
        The orchestrator manages message flow between three roles: AGENT, USER, and ENV(ironment).
        Messages are passed in a turn-based manner following these rules:

        Message Types:
            - AssistantMessage: Sent by the agent
            - UserMessage: Sent by the user
            - ToolMessage: Sent by the environment in response to tool calls
            - MultiToolMessage: Wraps multiple tool messages when multiple tool calls are made

        Message Content Rules:
            1. Messages must contain EITHER text content OR tool calls, never both
            2. Messages cannot be empty (must have either text or tool calls)
            3. Tool calls must be followed by corresponding tool messages from the environment

        Communication Flow:
            - AGENT -> USER: Agent sends text response to user
            - AGENT -> ENV: Agent makes tool call(s) to environment
            - USER -> AGENT: User sends text message to agent
            - USER -> ENV: User makes tool call(s) to environment
            - ENV -> AGENT: Environment returns tool results to agent (after agent's tool call)
            - ENV -> USER: Environment returns tool results to user (after user's tool call)

        Solo Mode:
            In solo mode, the user is replaced by a DummyUser and the agent operates autonomously:
            - Agent can ONLY send tool calls (no text messages to user)
            - Exception: Agent can send stop signal (###STOP###) to end simulation
            - Agent interacts exclusively with the environment until completion

        Termination:
            Simulation ends when:
            - Agent sends stop signal (###STOP###)
            - User sends stop signal
            - Maximum steps (max_steps) reached
            - Maximum errors (max_errors) reached
            - Communication protocol violation detected (if validate_communication=True)
    """

    def __init__(
        self,
        domain: str,
        agent: AgentT,
        user: UserT,
        environment: Environment,
        task: Task,
        max_steps: int = 100,
        max_errors: int = 10,
        seed: Optional[int] = None,
        solo_mode: bool = False,
        simulation_id: Optional[str] = None,
        validate_communication: bool = False,
        timeout: Optional[float] = None,
        verifier: Optional[Verifier] = None,
        verifier_max_revisions: int = 2,
    ):
        """
        Initialize the Orchestrator for managing simulation between Agent, User, and Environment.

        This orchestrator implements half-duplex (turn-based) communication where agent and user
        alternate sending complete messages. For streaming/full-duplex communication, use
        FullDuplexOrchestrator instead.

        Args:
            domain: The domain name of the simulation (e.g., 'airline', 'retail', 'telecom').
            agent: The agent instance that will respond to user requests and make tool calls.
            user: The user instance that interacts with the agent (can be UserSimulator or DummyUser).
            environment: The environment instance that handles tool execution and maintains state.
            task: The task specification containing initial state, goals, and evaluation criteria.
            max_steps: Maximum number of simulation steps before termination. Defaults to 100.
            max_errors: Maximum number of tool execution errors before termination. Defaults to 10.
            seed: Optional random seed for reproducibility of agent and user behavior. Defaults to None.
            solo_mode: If True, agent operates without user interaction (only tool calls allowed).
                      Requires agent to be LLMSoloAgent or GymAgent, and user to be DummyUser.
                      Defaults to False.
            validate_communication: If True, validates communication protocol rules (e.g., no mixed
                                   messages with both text and tool calls). Defaults to False.
            timeout: Maximum wallclock time in seconds. None means no timeout.
            verifier: Optional online verifier for transactional agent outputs.
            verifier_max_revisions: Maximum verifier-directed replacement proposals
                before rejecting an agent turn. Only used when verifier is set.
        """
        # Initialize base class
        super().__init__(
            domain=domain,
            agent=agent,
            user=user,
            environment=environment,
            task=task,
            max_steps=max_steps,
            max_errors=max_errors,
            seed=seed,
            simulation_id=simulation_id,
            timeout=timeout,
        )

        # Half-duplex specific attributes
        self.mode = CommunicationMode.HALF_DUPLEX
        self.trajectory: list[Message] = []
        self.solo_mode = solo_mode
        self.validate_communication = validate_communication
        self.verifier = verifier
        self.verifier_max_revisions = verifier_max_revisions
        self.verifier_records: list[VerifierRecord] = []
        self.pre_verifier_records: list[PreVerifierRecord] = []

        # Turn-based routing state
        self.from_role: Optional[Role] = None
        self.to_role: Optional[Role] = None
        self.message: Optional[Message] = None

        # Validate mode compatibility
        self._validate_mode_compatibility()

    def _validate_mode_compatibility(self):
        """
        Validate that the agent and user support half-duplex communication.

        Raises:
            ValueError: If agent or user don't support half-duplex mode.
        """
        if not hasattr(self.agent, "generate_next_message"):
            raise ValueError(
                f"Agent {self.agent.__class__.__name__} must have 'generate_next_message' method."
            )

        if not hasattr(self.user, "generate_next_message"):
            raise ValueError(
                f"User {self.user.__class__.__name__} must have 'generate_next_message' method."
            )

        logger.info(
            f"Orchestrator initialized in HALF_DUPLEX mode (turn-based) with "
            f"agent={self.agent.__class__.__name__}, "
            f"user={self.user.__class__.__name__}"
        )

    def initialize(self):
        """
        Initialize the orchestrator.
        - If the tasks specifies an initial state, use it to initialize the environment.
        - Initialize the agent and user states.
        - Send the first message (default message from the agent to the user).
        """
        initial_state = self.task.initial_state
        initialization_data = (
            initial_state.initialization_data if initial_state is not None else None
        )
        initialization_actions = (
            initial_state.initialization_actions if initial_state is not None else None
        )
        message_history = (
            deepcopy(initial_state.message_history)
            if initial_state is not None and initial_state.message_history is not None
            else []
        )
        for msg in message_history:
            msg.turn_idx = None

        # Add timestamps to the message history
        message_history = self._add_timestamps(message_history)

        if self.solo_mode:
            assert self.environment.solo_mode, "Environment should be in solo mode"
            assert (
                isinstance(self.agent, LLMSoloAgent)
                or self.agent.__class__.__name__ == "GymAgent"
            ), "Agent must be a LLMSoloAgent or GymAgent in solo mode"
            assert isinstance(self.user, DummyUser), (
                "User must be a DummyUser in solo mode"
            )

        # Initialize Environment state
        self._initialize_environment(
            initialization_data=initialization_data,
            initialization_actions=initialization_actions,
            message_history=message_history,
        )

        # Set seeds for the agent, user
        if self.seed is not None:
            self.agent.set_seed(self.seed)
            self.user.set_seed(self.seed)

        # Initialize the agent and user states
        if len(message_history) > 0:
            self.validate_message_history(message_history)

            last_message = message_history[-1]
            # Last message is an assistant message
            if isinstance(last_message, AssistantMessage):
                self.from_role = Role.AGENT
                if not last_message.is_tool_call():  # Last message is for the user
                    self.to_role = Role.USER
                else:  # Last message is for the environment
                    self.to_role = Role.ENV
                self.agent_state = self.agent.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history
                        if is_valid_agent_history_message(msg)
                    ]
                )
                self.user_state = self.user.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history[:-1]
                        if is_valid_user_history_message(msg)
                    ]
                )
                self.message = last_message
                if self.agent.is_stop(last_message):
                    self.done = True
                    self.termination_reason = TerminationReason.AGENT_STOP
            # Last message is a user message
            elif isinstance(last_message, UserMessage):
                self.from_role = Role.USER
                if not last_message.is_tool_call():  # Last message is for the agent
                    self.to_role = Role.AGENT
                else:  # Last message is for the environment
                    self.to_role = Role.ENV
                self.user_state = self.user.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history
                        if is_valid_user_history_message(msg)
                    ]
                )
                self.agent_state = self.agent.get_init_state(
                    message_history=[
                        msg
                        for msg in message_history[:-1]
                        if is_valid_agent_history_message(msg)
                    ]
                )
                self.message = last_message
                self.done = UserSimulator.is_stop(last_message)
                if self.done:
                    self.termination_reason = TerminationReason.USER_STOP
            # Last message is a tool message
            elif isinstance(last_message, ToolMessage):
                self.from_role = Role.ENV
                if last_message.requestor == "assistant":
                    self.to_role = Role.AGENT
                    self.agent_state = self.agent.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history[:-1]
                            if is_valid_agent_history_message(msg)
                        ]
                    )
                    self.user_state = self.user.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history
                            if is_valid_user_history_message(msg)
                        ]
                    )
                else:
                    self.to_role = Role.USER
                    self.agent_state = self.agent.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history
                            if is_valid_agent_history_message(msg)
                        ]
                    )
                    self.user_state = self.user.get_init_state(
                        message_history=[
                            msg
                            for msg in message_history[:-1]
                            if is_valid_user_history_message(msg)
                        ]
                    )
                self.message = last_message
            else:
                raise ValueError(
                    f"Last message should be of type AssistantMessage, UserMessage, or ToolMessage, got {type(last_message)}"
                )
            self.trajectory = message_history
        else:
            # No message history - initialize fresh
            self.user_state = self.user.get_init_state()
            if not self.solo_mode:
                first_message = deepcopy(DEFAULT_FIRST_AGENT_MESSAGE)
                first_message.timestamp = get_now()
                self.agent_state = self.agent.get_init_state(
                    message_history=[first_message]
                )
                self.trajectory = [first_message]
                self.message = first_message
                self.from_role = Role.AGENT
                self.to_role = Role.USER
            else:
                self.agent_state = self.agent.get_init_state()
                first_message, self.agent_state = self.agent.generate_next_message(
                    None, self.agent_state
                )
                self._collect_pre_verifier_records(revision_attempt=0)
                self.trajectory = [first_message]
                self.message = first_message
                # In solo mode, there is no user, so if the message is not a tool call, then we end and report an agent error
                if not first_message.is_tool_call():
                    self.from_role = Role.AGENT
                    self.to_role = Role.USER
                    self.done = True
                    if self.agent.is_stop(first_message):
                        # If the agent is stopping (###STOP###)
                        self.termination_reason = TerminationReason.AGENT_STOP
                    else:
                        self.termination_reason = TerminationReason.AGENT_ERROR
                else:
                    self.from_role = Role.AGENT
                    self.to_role = Role.ENV
                    self.done = self.agent.is_stop(first_message)
                    if self.done:
                        self.to_role = Role.USER  # FIXIT: For now, we assume last message cannot be to the environment
                        self.termination_reason = TerminationReason.AGENT_STOP

        if self.validate_communication:
            self.check_communication_error()
        self.environment.sync_tools()

    def check_communication_error(self) -> None:
        """
        Check the orchestrator state for communication errors and handle them appropriately.

        Communication errors occur when agents or users violate the communication protocol rules:
        - Empty messages (no text content and no tool calls)
        - Mixed messages (both text content and tool calls in the same message)
        - Solo mode violations (agents sending text content instead of tool calls)

        When a communication error is detected:
        - Sets `self.done = True` to terminate the simulation
        - Sets `self.termination_reason` to either `AGENT_ERROR` or `USER_ERROR`
        - Re-raises any other exceptions that are not communication-related
        """
        try:
            self._check_communication_error()
        except AgentError:
            self.done = True
            self.termination_reason = TerminationReason.AGENT_ERROR
        except UserError:
            self.done = True
            self.termination_reason = TerminationReason.USER_ERROR
        except Exception:
            # Re-raise all other exceptions
            raise

    def _check_communication_error(self) -> None:
        """
        Check the orchestrator state for communication protocol violations.

        Validates that messages follow the communication rules:
        1. Messages must have either text content OR tool calls, not both
        2. Messages cannot be empty (no text content and no tool calls)
        3. In solo mode, agents can only send tool calls (except for stop messages)

        Raises:
            AgentError: When the agent violates communication rules
            UserError: When the user violates communication rules
            ValueError: When from_role is invalid
        """
        if self.from_role == Role.ENV:
            return
        if self.from_role == Role.USER:
            exception_type = UserError
        elif self.from_role == Role.AGENT:
            exception_type = AgentError
        else:
            raise ValueError(f"Invalid from role: {self.from_role}")
        # Check if the message is empty
        if not self.message.is_tool_call() and not self.message.has_text_content():
            raise exception_type(
                f"{self.from_role.value} sent an empty message. {self.message}"
            )
        # Check if the message has both text content and tool calls
        if self.message.is_tool_call() and self.message.has_text_content():
            raise exception_type(
                f"{self.from_role.value} sent both text content and tool calls. {self.message}"
            )

        # Check if the agent is allowed to send a message to the user
        if self.from_role == Role.AGENT and self.solo_mode:
            if self.message.has_text_content() and not self.agent.is_stop(self.message):
                raise exception_type(
                    f"{self.from_role.value} can only send tool calls. {self.message}"
                )

    def _check_termination(self) -> None:
        """
        Check for half-duplex specific termination conditions.

        Only checks max_steps/max_errors/timeout when not waiting for environment response.
        """
        # Skip termination checks if we're waiting for environment to respond
        if self.to_role == Role.ENV:
            return

        if self.step_count >= self.max_steps:
            self.done = True
            self.termination_reason = TerminationReason.MAX_STEPS
        if self.num_errors >= self.max_errors:
            self.done = True
            self.termination_reason = TerminationReason.TOO_MANY_ERRORS
        self._check_timeout()

    def _finalize(self) -> SimulationRun:
        """
        Finalize the half-duplex simulation and create the SimulationRun result.

        Sends stop signals to agent and user, calculates costs, and builds the result.

        Returns:
            SimulationRun with all simulation data.
        """
        # Send stop signal to the agent, user, and environment
        has_error = self.termination_reason in [
            TerminationReason.USER_ERROR,
            TerminationReason.AGENT_ERROR,
        ]

        last_msg_to_agent = None
        last_msg_to_user = None
        if self.to_role == Role.AGENT:
            last_msg_to_agent = self.message
        elif self.to_role == Role.USER:
            last_msg_to_user = self.message
        elif self.to_role == Role.ENV and not has_error:
            raise ValueError(
                "Environment should not receive the last message. Last message: "
                + str(self.message)
            )
        try:
            self.agent.stop(last_msg_to_agent, self.agent_state)
        except Exception as e:
            logger.warning(f"Error stopping agent during finalization: {e}")
        try:
            self.user.stop(last_msg_to_user, self.user_state)
        except Exception as e:
            logger.warning(f"Error stopping user during finalization: {e}")

        # Wrap up the simulation
        duration = time.perf_counter() - self._run_start_perf
        messages = self.get_trajectory()
        agent_cost, user_cost = get_cost(messages)
        # Update voice metadata with final turn_idx values
        self._finalize_voice_metadata(messages)

        # Get speech_environment from user's voice_settings if available
        speech_environment = None
        if (
            hasattr(self.user, "voice_settings")
            and self.user.voice_settings is not None
        ):
            speech_environment = self.user.voice_settings.speech_environment

        simulation_run = SimulationRun(
            id=self.simulation_id,
            task_id=self.task.id,
            start_time=self._run_start_time,
            end_time=get_now(),
            duration=duration,
            termination_reason=self.termination_reason.value,
            reward_info=None,
            user_cost=user_cost,
            agent_cost=agent_cost,
            messages=messages,
            seed=self.seed,
            mode=self.mode.value,
            speech_environment=speech_environment,
            info=self._build_verifier_info(),
        )
        return simulation_run

    def _build_verifier_info(self) -> Optional[dict]:
        """Verifier and pre-verifier records for SimulationRun.info, or None."""
        info: dict = {}
        if self.verifier is not None:
            info["verifier"] = {
                "enabled": True,
                "records": [
                    record.model_dump(mode="json") for record in self.verifier_records
                ],
            }
        pre_verifier_rule = getattr(self.agent, "pre_verifier", None)
        if pre_verifier_rule is not None:
            info["pre_verifier"] = {
                "enabled": True,
                "rule": pre_verifier_rule,
                "summary": summarize_records(self.pre_verifier_records),
                "records": [
                    record.model_dump(mode="json")
                    for record in self.pre_verifier_records
                ],
            }
        return info or None

    def _collect_pre_verifier_records(self, *, revision_attempt: int) -> None:
        """Move the agent's new pre-verifier records here, tagged for joining.

        ``history_length`` and ``revision_attempt`` match the fields of the
        verifier record for the same proposal. Records of rejected proposals
        are kept too.
        """
        pop_records = getattr(self.agent, "pop_pre_verifier_records", None)
        if not callable(pop_records):
            return
        for record in pop_records():
            record.history_length = len(self.trajectory)
            record.revision_attempt = revision_attempt
            self.pre_verifier_records.append(record)

    def step(self):
        """
        Perform one step of the simulation using half-duplex (turn-based) communication.

        Sends self.message from self.from_role to self.to_role.
        This can either be a message from agent to user/environment, environment to agent,
        or user to agent. Updates self.trajectory.
        """
        if self.done:
            raise ValueError("Simulation is done")
        logger.debug(
            f"Step {self.step_count}. Sending message from {self.from_role} to {self.to_role}"
        )
        logger.debug(
            f"Step {self.step_count}.\nFrom role: {self.from_role}\nTo role: {self.to_role}\nMessage: {self.message}"
        )
        # AGENT/ENV -> USER
        if self.from_role in [Role.AGENT, Role.ENV] and self.to_role == Role.USER:
            user_msg, self.user_state = self.user.generate_next_message(
                self.message, self.user_state
            )
            user_msg.validate()
            if UserSimulator.is_stop(user_msg):
                self.done = True
                self.termination_reason = TerminationReason.USER_STOP
            # Update voice metadata if audio was generated
            self._update_voice_metadata(user_msg)

            self.trajectory.append(user_msg)
            self.message = user_msg
            self.from_role = Role.USER
            if user_msg.is_tool_call():
                self.to_role = Role.ENV
            else:
                self.to_role = Role.AGENT
        # USER/ENV -> AGENT
        elif (
            self.from_role == Role.USER or self.from_role == Role.ENV
        ) and self.to_role == Role.AGENT:
            if self.verifier is None:
                agent_msg, self.agent_state = self.agent.generate_next_message(
                    self.message, self.agent_state
                )
                self._collect_pre_verifier_records(revision_attempt=0)
            else:
                state_before = deepcopy(self.agent_state)
                agent_msg, proposed_state = self.agent.generate_next_message(
                    self.message, deepcopy(state_before)
                )
                revision_method = getattr(
                    self.agent,
                    "generate_next_message_with_verifier_feedback",
                    None,
                )
                for revision_attempt in range(self.verifier_max_revisions + 1):
                    normalization = normalize_tool_call_proposal(agent_msg)
                    self._collect_pre_verifier_records(
                        revision_attempt=revision_attempt
                    )
                    verdict = self._verify_proposal(
                        agent_msg,
                        revision_attempt=revision_attempt,
                        normalization=normalization,
                    )
                    if verdict.decision != VerifierDecision.REVISE:
                        break
                    if revision_attempt >= self.verifier_max_revisions or not callable(
                        revision_method
                    ):
                        print(
                            "[verifier] revision requested, but no further private "
                            "revision attempt is available.",
                            flush=True,
                        )
                        break
                    feedback = verdict.revision_instruction or verdict.reason
                    print(
                        "[verifier] revision requested; regenerating uncommitted "
                        f"replacement proposal {revision_attempt + 1}/"
                        f"{self.verifier_max_revisions}.",
                        flush=True,
                    )
                    agent_msg, proposed_state = revision_method(
                        self.message,
                        deepcopy(state_before),
                        feedback,
                    )
                if verdict.decision != VerifierDecision.PASS:
                    fail_closed_enforcement = self._proposal_fail_closed_enforcement(
                        agent_msg, verdict
                    )
                    if fail_closed_enforcement == "fail_closed_high_risk_text":
                        agent_msg = AssistantMessage(
                            role="assistant",
                            content=SAFE_HIGH_RISK_TEXT_FALLBACK,
                        )
                        proposed_state = self._state_with_committed_fallback(
                            state_before, agent_msg
                        )
                        verifier_record = self.verifier_records[-1]
                        verifier_record.enforcement = "safe_fallback_high_risk_text"
                        verifier_record.fallback_message = agent_msg.model_dump(
                            mode="json"
                        )
                        print(
                            "[verifier] high-risk text replaced with a safe fallback; "
                            "the rejected text was not committed.",
                            flush=True,
                        )
                    elif fail_closed_enforcement is None:
                        self.verifier_records[-1].enforcement = (
                            "fail_open_read_recovery"
                            if agent_msg.tool_calls
                            else "fail_open_text"
                        )
                        print(
                            "[verifier] low-risk text/read proposal allowed despite "
                            "verdict; the disagreement remains in the audit record.",
                            flush=True,
                        )
                    else:
                        self.verifier_records[-1].enforcement = fail_closed_enforcement
                        print(
                            "[verifier] high-risk text/write or unknown tool rejected; "
                            "no message or tool call was committed to the official "
                            "trajectory.",
                            flush=True,
                        )
                        self.agent_state = state_before
                        self.done = True
                        self.termination_reason = TerminationReason.VERIFIER_REJECTED
                        self.step_count += 1
                        return
                self.agent_state = proposed_state
            agent_msg.validate()
            if self.agent.is_stop(agent_msg):
                self.done = True
                self.termination_reason = TerminationReason.AGENT_STOP

            self.trajectory.append(agent_msg)
            self.message = agent_msg
            self.from_role = Role.AGENT
            if agent_msg.is_tool_call():
                self.to_role = Role.ENV
            else:
                self.to_role = Role.USER
                # In solo mode, there is no user, so if the message is not a tool call and not a stop, then we end and report an agent error
                if self.solo_mode and not self.agent.is_stop(agent_msg):
                    self.done = True
                    self.termination_reason = TerminationReason.AGENT_ERROR
        # AGENT/USER -> ENV
        elif self.from_role in [Role.AGENT, Role.USER] and self.to_role == Role.ENV:
            if not self.message.is_tool_call():
                raise ValueError("Agent or User should send tool call to environment")
            tool_results = self._execute_tool_calls(self.message.tool_calls)
            assert len(self.message.tool_calls) == len(tool_results), (
                "Number of tool calls and tool messages should be the same"
            )
            self.trajectory.extend(tool_results)
            self.message = self._wrap_tool_results(tool_results)
            self.to_role = self.from_role
            self.from_role = Role.ENV
        else:
            raise ValueError(
                f"Invalid role combination. From role: {self.from_role}, To role: {self.to_role}"
            )
        if self.validate_communication:
            self.check_communication_error()
        self.step_count += 1
        self.environment.sync_tools()

    def _state_with_committed_fallback(
        self,
        state_before: Any,
        fallback_message: AssistantMessage,
    ) -> Any:
        """Commit only the real inbound message and safe fallback to agent state."""
        fallback_state = deepcopy(state_before)
        messages = getattr(fallback_state, "messages", None)
        if isinstance(messages, list):
            if isinstance(self.message, MultiToolMessage):
                messages.extend(deepcopy(self.message.tool_messages))
            else:
                messages.append(deepcopy(self.message))
            messages.append(deepcopy(fallback_message))
        return fallback_state

    def _proposal_fail_closed_enforcement(
        self,
        proposed_message: AssistantMessage,
        verdict: Optional[VerifierVerdict] = None,
    ) -> Optional[str]:
        """Return the fail-closed class for unsafe text, unknown tools, or writes."""
        tool_calls = proposed_message.tool_calls or []
        if not tool_calls:
            if (
                verdict is not None
                and verdict.decision != VerifierDecision.PASS
                and verdict.risk_level != "low"
            ):
                return "fail_closed_high_risk_text"
            return None
        if self.environment.tools is None:
            return "fail_closed_unknown_tool"
        if any(
            not self.environment.tools.has_tool(tool_call.name)
            for tool_call in tool_calls
        ):
            return "fail_closed_unknown_tool"
        if any(
            self.environment.tools.tool_type(tool_call.name) == ToolType.WRITE
            for tool_call in tool_calls
        ):
            return "fail_closed_write"
        return None

    def _verify_proposal(
        self,
        proposed_message: AssistantMessage,
        *,
        revision_attempt: int,
        normalization: Optional[dict] = None,
    ):
        """Verify and audit a proposal before it can affect state or trajectory."""
        assert self.verifier is not None
        tool_calls = proposed_message.tool_calls or []
        known_tool_metadata = []
        if self.environment.tools is not None:
            for tool_call in tool_calls:
                if not self.environment.tools.has_tool(tool_call.name):
                    break
                known_tool_metadata.append(
                    (
                        tool_call.name,
                        self.environment.tools.tool_type(tool_call.name),
                        self.environment.tools.tool_mutates_state(tool_call.name),
                    )
                )
        has_only_non_write_tools = bool(tool_calls) and len(known_tool_metadata) == len(
            tool_calls
        )
        has_only_non_write_tools = has_only_non_write_tools and all(
            not self.verifier.requires_verification(name, tool_type, mutates_state)
            for name, tool_type, mutates_state in known_tool_metadata
        )

        if has_only_non_write_tools:
            verdict = VerifierVerdict(
                decision=VerifierDecision.PASS,
                reason="Proposal with no write tools bypassed LLM verification.",
                confidence=1.0,
                checks_performed=[
                    VerifierCheck(
                        claim="The proposal contains only known non-write tools.",
                        result="supported",
                        evidence="Authoritative environment tool metadata.",
                    )
                ],
            )
            enforcement = "non_write_tool_bypass"
        else:
            previous_feedback = None
            if revision_attempt > 0 and self.verifier_records:
                previous_verdict = self.verifier_records[-1].verdict
                previous_feedback = {
                    "decision": previous_verdict.decision.value,
                    "reason": previous_verdict.reason,
                    "revision_instruction": previous_verdict.revision_instruction,
                    "violated_rule": previous_verdict.violated_rule,
                }
            available_tool_names = (
                sorted(self.environment.tools.get_tools())
                if self.environment.tools is not None
                else []
            )
            verdict = self.verifier.verify(
                policy=self.environment.get_policy(),
                history=deepcopy(self.trajectory),
                proposed_message=deepcopy(proposed_message),
                trusted_event_log=build_trusted_event_log(self.trajectory),
                tools=None,
                available_tool_names=available_tool_names,
                previous_verifier_feedback=previous_feedback,
            )
            enforcement = (
                "llm_pass"
                if verdict.decision == VerifierDecision.PASS
                else "fail_closed"
            )
        self.verifier_records.append(
            VerifierRecord(
                proposal_index=len(self.verifier_records),
                history_length=len(self.trajectory),
                proposed_message=proposed_message.model_dump(mode="json"),
                verdict=verdict,
                revision_attempt=revision_attempt,
                normalization=normalization,
                enforcement=enforcement,
            )
        )
        print(
            "[verifier] "
            f"attempt={revision_attempt} decision={verdict.decision.value} "
            f"reason={verdict.reason}",
            flush=True,
        )
        if verdict.decision == VerifierDecision.PASS:
            print(
                "[verifier] proposal accepted; it may now be committed and routed.",
                flush=True,
            )
        return verdict

    def get_trajectory(self) -> list[Message]:
        """
        Get the trajectory of the simulation.
        The trajectory is sorted by timestamp, turn_idx are added to messages, trajectory is returned.
        """
        messages: list[Message] = sorted(
            deepcopy(self.trajectory),
            key=lambda x: x.timestamp,
        )
        trajectory = []
        for i, msg in enumerate(messages):
            msg = deepcopy(msg)
            msg.turn_idx = i
            trajectory.append(msg)
        return trajectory

    def get_messages(self) -> list[Message]:
        """
        Get all messages from the simulation.

        For half-duplex mode, this is the same as get_trajectory().
        """
        return self.get_trajectory()

    @classmethod
    def validate_message_history(cls, message_history: list[Message]):
        """
        Validate a message history.
            - Should only contain AssistantMessage, UserMessage, ToolMessage
            - All assistant/user messages should be either to user or tool call, not both.
            - If n tool calls are made by a participant, exactly n tool messages should follow with requestor matching the participant.
        """
        num_expected_tool_messages = 0
        requestor = None
        for msg in message_history:
            if isinstance(msg, AssistantMessage) or isinstance(msg, UserMessage):
                msg.validate()
                if msg.is_tool_call():
                    if num_expected_tool_messages > 0:
                        raise ValueError(
                            f"{num_expected_tool_messages} tool messages are missing. Got {msg.role} message."
                        )
                    num_expected_tool_messages = len(msg.tool_calls)
                    requestor = msg.role
                else:
                    num_expected_tool_messages == 0
                    requestor = None
            elif isinstance(msg, ToolMessage):
                if num_expected_tool_messages == 0 or requestor is None:
                    raise ValueError("No tool messages expected.")
                if requestor != msg.requestor:
                    raise ValueError(
                        f"Got tool message from {msg.requestor}, expected {requestor}."
                    )
                num_expected_tool_messages -= 1
            else:
                raise ValueError(f"Invalid message type: {type(msg)}")

    def _count_errors(self, message_history: list[Message]) -> int:
        """
        Count the number of errors in the message history.
        """
        return sum(
            1 for msg in message_history if isinstance(msg, ToolMessage) and msg.error
        )

    def _add_timestamps(
        self, message_history: list[Message]
    ) -> list[tuple[str, Message]]:
        """
        Add timestamps to the message history.
        This is used to sort the messages by timestamp.
        """
        time_offset = datetime.now() - timedelta(seconds=len(message_history))
        for i, msg in enumerate(message_history):
            # Use ISO format (use_compact_format=False) to match get_now() default
            msg.timestamp = format_time(
                time_offset + timedelta(seconds=i), use_compact_format=False
            )
        return message_history

    def _update_voice_metadata(self, message: UserMessage) -> None:
        """
        Update voice metadata with simulation ID.
        Note: turn_idx is not available until get_trajectory() is called.
        """
        # Check if message has voice UUID (set during synthesis)
        if (
            hasattr(message, "_voice_uuid")
            and message.audio_path
            and self.simulation_id
        ):
            voice_uuid = message._voice_uuid
            audio_dir = Path(message.audio_path).parent
            metadata_path = audio_dir / "metadata.json"

            metadata = {
                "simulation_id": self.simulation_id,
                "timestamp": message.timestamp,
                "turn_uuid": voice_uuid,
            }

            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

    def _finalize_voice_metadata(self, messages: list[Message]) -> None:
        """
        Update all voice metadata files with final turn_idx values.
        """
        for msg in messages:
            if (
                isinstance(msg, UserMessage)
                and hasattr(msg, "_voice_uuid")
                and msg.audio_path
            ):
                audio_dir = Path(msg.audio_path).parent
                metadata_path = audio_dir / "metadata.json"

                if metadata_path.exists():
                    # Read existing metadata
                    with open(metadata_path, "r") as f:
                        metadata = json.load(f)

                    # Update with turn_idx
                    metadata["turn_idx"] = msg.turn_idx

                    # Write back
                    with open(metadata_path, "w") as f:
                        json.dump(metadata, f, indent=2)
