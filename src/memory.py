import logging
from typing import List
from src.schemas import ChatMessage
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConversationMemory:
    """
    Manages in-memory session conversation history.
    Isolates chat history from policy vector store.
    """

    def __init__(self, max_turns: int = config.MAX_HISTORY_TURNS):
        self.max_turns = max_turns
        self.messages: List[ChatMessage] = []

    def add_user_message(self, content: str) -> ChatMessage:
        msg = ChatMessage(role="user", content=content)
        self.messages.append(msg)
        self._trim_history()
        return msg

    def add_assistant_message(
        self,
        content: str,
        rewritten_query: str = None,
        needs_rewrite: bool = False,
        sources: list = None,
        debug_info: dict = None,
    ) -> ChatMessage:
        msg = ChatMessage(
            role="assistant",
            content=content,
            rewritten_query=rewritten_query,
            needs_rewrite=needs_rewrite,
            sources=sources or [],
            debug_info=debug_info,
        )
        self.messages.append(msg)
        self._trim_history()
        return msg

    def _trim_history(self) -> None:
        """Enforces MAX_HISTORY_TURNS limit."""
        # 1 turn = 1 user message + 1 assistant message (2 messages)
        max_messages = self.max_turns * 2
        if len(self.messages) > max_messages:
            self.messages = self.messages[-max_messages:]

    def get_recent_history_str(self, num_turns: int = 5) -> str:
        """
        Formats recent turns as text string for query rewriter or LLM context.
        """
        recent = self.messages[-(num_turns * 2) :]
        formatted_turns = []
        for msg in recent:
            role_label = "User" if msg.role == "user" else "Assistant"
            formatted_turns.append(f"{role_label}: {msg.content}")
        return "\n".join(formatted_turns)

    def clear(self) -> None:
        """Clears all session chat history."""
        self.messages.clear()
        logger.info("Cleared conversation memory.")
