import os
import logging
from typing import List, Dict, Any
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from src.schemas import RetrievalResult, SourceCitation
from src.prompts import GROUNDED_QA_SYSTEM_PROMPT, GROUNDED_QA_USER_PROMPT_TEMPLATE
from src.context_builder import build_context
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class GroundedAnswerGenerator:
    """
    Generates grounded answers using Groq LLM based on retrieved policy context and session memory.
    Enforces strict grounding, confidence threshold check, and citation metadata extraction.
    """

    def __init__(self, api_key: str = None, model_name: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY") or config.GROQ_API_KEY
        self.model_name = model_name or os.getenv("GROQ_MODEL") or config.GROQ_MODEL
        self.llm = None
        self._init_llm()

    def _init_llm(self):
        current_key = self.api_key or os.getenv("GROQ_API_KEY") or config.GROQ_API_KEY
        current_model = self.model_name or os.getenv("GROQ_MODEL") or config.GROQ_MODEL
        if current_key:
            try:
                self.api_key = current_key
                self.model_name = current_model
                self.llm = ChatGroq(
                    groq_api_key=current_key,
                    model_name=current_model,
                    temperature=0.1,
                )
            except Exception as e:
                logger.error(f"Failed to initialize ChatGroq generator: {e}")

    def generate_answer(
        self,
        query: str,
        reranked_chunks: List[RetrievalResult],
        history_str: str = "",
    ) -> Dict[str, Any]:
        """
        Generates grounded QA response.

        Returns dict with:
        - 'answer': str
        - 'citations': List[SourceCitation]
        - 'low_confidence': bool
        """
        # Ensure LLM is initialized
        if self.llm is None:
            self._init_llm()

        # Check if query is asking about the conversation history itself
        is_meta_history_query = bool(
            history_str.strip() and any(
                kw in query.lower() for kw in [
                    "what question", "have i asked", "did i ask", "my previous", "what did i ask",
                    "summarize our chat", "summarize what we discussed", "repeat what i asked"
                ]
            )
        )

        # 1. Check if chunks are empty (unless it's a conversation history question)
        if not reranked_chunks and not is_meta_history_query:
            return {
                "answer": "I could not find sufficient information in the available company policies to answer your question.",
                "citations": [],
                "low_confidence": True,
            }

        # 2. Check Retrieval Confidence Threshold (bypassed for meta session questions)
        top_score = reranked_chunks[0].score if reranked_chunks else -999.0
        if not is_meta_history_query and top_score < config.RERANKER_THRESHOLD:
            logger.info(f"Top reranker score ({top_score:.4f}) is below threshold ({config.RERANKER_THRESHOLD}). Flagging as low confidence.")
            return {
                "answer": "I could not find sufficient relevant information in the available company policies to answer your question.",
                "citations": [],
                "low_confidence": True,
            }

        # 3. Build context & citations
        context_text, citations = build_context(reranked_chunks) if reranked_chunks else ("No direct policy chunks retrieved.", [])

        # 4. Check if LLM is configured
        if not self.llm or not self.api_key:
            error_msg = (
                "⚠️ **Groq API key is not configured.**\n\n"
                "Please enter your Groq API key in the left sidebar to generate AI answers from the policy context below.\n\n"
                "**Retrieved Policy Context:**\n" + context_text
            )
            return {
                "answer": error_msg,
                "citations": citations,
                "low_confidence": False,
            }

        # 5. Build prompt & call Groq LLM
        user_prompt = GROUNDED_QA_USER_PROMPT_TEMPLATE.format(
            context=context_text,
            history=history_str.strip() if history_str.strip() else "No prior history.",
            query=query,
        )

        try:
            response = self.llm.invoke(
                [
                    SystemMessage(content=GROUNDED_QA_SYSTEM_PROMPT),
                    HumanMessage(content=user_prompt),
                ]
            )
            answer_text = response.content.strip()
            logger.info("Successfully generated grounded answer from Groq LLM.")

            return {
                "answer": answer_text,
                "citations": citations,
                "low_confidence": False,
            }

        except Exception as e:
            logger.error(f"Error during Groq LLM generation: {e}")
            return {
                "answer": f"An error occurred while generating the answer: {str(e)}",
                "citations": citations,
                "low_confidence": False,
            }
