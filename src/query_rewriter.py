import os
import logging
import json
from typing import Tuple
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from src.schemas import QueryRewriteResponse
from src.prompts import QUERY_REWRITER_SYSTEM_PROMPT
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryRewriter:
    """
    Evaluates current user query against conversation history and rewrites context-dependent queries.
    """

    def __init__(self, api_key: str = None, model_name: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY") or config.GROQ_API_KEY
        self.model_name = model_name or os.getenv("GROQ_MODEL") or config.GROQ_MODEL
        self.raw_llm = None
        self._init_llm()

    def _init_llm(self):
        current_key = self.api_key or os.getenv("GROQ_API_KEY") or config.GROQ_API_KEY
        current_model = self.model_name or os.getenv("GROQ_MODEL") or config.GROQ_MODEL
        if current_key:
            try:
                self.api_key = current_key
                self.model_name = current_model
                self.raw_llm = ChatGroq(
                    groq_api_key=current_key,
                    model_name=current_model,
                    temperature=0.0,
                )
            except Exception as e:
                logger.error(f"Failed to initialize ChatGroq for QueryRewriter: {e}")

    def rewrite_query_if_needed(self, current_query: str, history_str: str) -> Tuple[str, bool]:
        """
        Determines whether current_query requires rewriting based on history_str.

        Returns:
            Tuple[rewritten_query, needs_rewrite]
        """
        if self.raw_llm is None:
            self._init_llm()

        if not history_str.strip() or not self.raw_llm:
            logger.info("No conversation history or Groq LLM unconfigured. Keeping query unchanged.")
            return current_query, False

        user_input = (
            f"CONVERSATION HISTORY:\n{history_str}\n\n"
            f"CURRENT USER QUERY:\n{current_query}\n\n"
            f"Respond strictly in JSON with format: {{\"needs_rewrite\": true/false, \"rewritten_query\": \"...\"}}"
        )

        try:
            response = self.raw_llm.invoke(
                [
                    SystemMessage(content=QUERY_REWRITER_SYSTEM_PROMPT),
                    HumanMessage(content=user_input),
                ]
            )

            content = response.content.strip()
            # Extract JSON object from output
            json_start = content.find("{")
            json_end = content.rfind("}") + 1
            if json_start != -1 and json_end != -1:
                json_str = content[json_start:json_end]
                data = json.loads(json_str)
                needs_rewrite = bool(data.get("needs_rewrite", False))
                rewritten_query = str(data.get("rewritten_query", current_query)).strip()

                if needs_rewrite and rewritten_query:
                    logger.info(f"Query rewritten: '{current_query}' -> '{rewritten_query}'")
                    return rewritten_query, True

            logger.info(f"Query is self-contained: '{current_query}'")
            return current_query, False

        except Exception as e:
            logger.error(f"Error during query rewriting LLM call: {e}")
            return current_query, False
