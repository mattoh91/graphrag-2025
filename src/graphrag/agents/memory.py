"""Conversation memory for agent state tracking."""

import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """A single turn in the conversation."""

    query: str
    answer: str
    timestamp: datetime = field(default_factory=datetime.now)
    sources: list[str] = field(default_factory=list)
    tool_calls: list[str] = field(default_factory=list)


class ConversationMemory:
    """Track conversation history for memory queries.

    Supports queries like:
    - "What was my first question?"
    - "What did you answer earlier?"
    - "Summarize our conversation"
    """

    def __init__(self, max_turns: int = 10):
        """Initialize conversation memory.

        Args:
            max_turns: Maximum turns to keep (oldest dropped when exceeded)
        """
        self.max_turns = max_turns
        self.history: list[ConversationTurn] = []

    def add_turn(
        self,
        query: str,
        answer: str,
        sources: list[str] | None = None,
        tool_calls: list[str] | None = None,
    ) -> None:
        """Add a conversation turn to memory.

        Args:
            query: User's question
            answer: Agent's response
            sources: Sources used for the answer
            tool_calls: Tools invoked during processing
        """
        turn = ConversationTurn(
            query=query,
            answer=answer,
            sources=sources or [],
            tool_calls=tool_calls or [],
        )
        self.history.append(turn)

        # Trim if over limit
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns :]

    def find_referenced_answer(self, reference: str) -> str | None:
        """Find an answer based on a reference like 'first', 'last', 'previous'.

        Args:
            reference: Reference string (first, last, previous, second, etc.)

        Returns:
            The referenced answer or None
        """
        if not self.history:
            return None

        reference = reference.lower()

        # Handle ordinal references
        ordinal_map = {
            "first": 0,
            "second": 1,
            "third": 2,
            "fourth": 3,
            "fifth": 4,
            "last": -1,
            "previous": -2,
            "most recent": -1,
        }

        for key, index in ordinal_map.items():
            if key in reference:
                try:
                    turn = self.history[index]
                    return f"Your question was: '{turn.query}'\nMy answer was: {turn.answer}"
                except IndexError:
                    return None

        return None

    def get_context_for_prompt(self, num_turns: int = 3) -> str:
        """Get recent conversation context for including in prompts.

        Args:
            num_turns: Number of recent turns to include

        Returns:
            Formatted conversation context
        """
        if not self.history:
            return "No previous conversation."

        recent = self.history[-num_turns:]
        formatted = []

        for i, turn in enumerate(recent, 1):
            formatted.append(f"Turn {i}:")
            formatted.append(f"  User: {turn.query}")
            formatted.append(f"  Assistant: {turn.answer[:200]}...")

        return "\n".join(formatted)

    def summarize(self) -> str:
        """Summarize the entire conversation.

        Returns:
            Summary of conversation topics and answers
        """
        if not self.history:
            return "No conversation history yet."

        summary = [f"Conversation summary ({len(self.history)} turns):"]

        for i, turn in enumerate(self.history, 1):
            summary.append(f"\n{i}. Q: {turn.query}")
            # Truncate long answers
            answer_preview = turn.answer[:100]
            if len(turn.answer) > 100:
                answer_preview += "..."
            summary.append(f"   A: {answer_preview}")

        return "\n".join(summary)

    def get_message_history(self) -> list[dict]:
        """Convert memory to Pydantic AI message format.

        Returns clean query/answer pairs only (no sources, reasoning, or tool calls).

        Returns:
            List of message dicts with 'role' and 'content' keys
        """
        messages = []
        for turn in self.history:
            messages.append({"role": "user", "content": turn.query})
            messages.append({"role": "assistant", "content": turn.answer})
        return messages

    def clear(self) -> None:
        """Clear all conversation history."""
        self.history = []
        logger.info("Conversation memory cleared")

    def __len__(self) -> int:
        return len(self.history)
