"""Answer generation module using the Google GenAI SDK (Gemini).

Builds a strictly grounded prompt from retrieved chunks and calls Gemini
(`gemini-2.5-flash`) so answers rely solely on the uploaded documents.
"""

import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

from rag.vector_store import SearchResult

DEFAULT_LLM_MODEL = "gemini-3.5-flash"
NOT_FOUND_RESPONSE = "I couldn't find this in the uploaded documents."


class MissingAPIKeyError(Exception):
    """Raised when GEMINI_API_KEY is missing or left as a placeholder."""


class GenerationError(Exception):
    """Raised when calling the Gemini API fails."""


def build_prompt(question: str, results: list[SearchResult]) -> str:
    """Format retrieved chunks and strict grounding rules into a Gemini prompt.

    What: Combines context snippets (with source + page labels) and the user
    question under clear instructions.
    Why: Explicit grounding rules tell the LLM not to use outside knowledge,
    which dramatically reduces hallucinations.
    """
    context_blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        chunk = item.chunk
        context_blocks.append(
            f"[Chunk {idx} | Source: {chunk.source} | Page: {chunk.page}]\n{chunk.text}"
        )

    context_text = "\n\n".join(context_blocks)

    return (
        "You are a helpful document Q&A assistant.\n"
        "Answer the user's question ONLY using the provided context chunks below.\n"
        "Rules:\n"
        "1. Do NOT use prior or outside knowledge.\n"
        "2. If the answer is not explicitly supported by the provided context, "
        f'reply with exactly: "{NOT_FOUND_RESPONSE}"\n'
        "3. Keep your answer concise, factual, and clear.\n\n"
        f"CONTEXT:\n{context_text}\n\n"
        f"QUESTION:\n{question.strip()}\n\n"
        "ANSWER:"
    )


class AnswerGenerator:
    """Calls Gemini to synthesize a grounded answer from retrieved chunks."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = DEFAULT_LLM_MODEL,
    ) -> None:
        """Store configuration and load GEMINI_API_KEY from `.env` if available.

        What: Loads environment variables and configures the target Gemini model.
        Why: Deferring the API key error until generation lets users upload and
        index PDFs even before configuring their key.
        """
        load_dotenv(override=True)
        raw_key = api_key if api_key is not None else (os.getenv("GEMINI_API_KEY") or "")
        resolved_key = raw_key.strip().strip('"').strip("'")
        if resolved_key.startswith("GEMINI_API_KEY="):
            resolved_key = resolved_key.split("=", 1)[1].strip().strip('"').strip("'")
        if resolved_key in {"your_gemini_api_key_here", "YOUR_REAL_GEMINI_KEY"}:
            resolved_key = ""

        self.api_key = resolved_key
        self.model_name = model_name
        self._client = genai.Client(api_key=self.api_key) if self.api_key else None

    def has_api_key(self) -> bool:
        """Check whether a non-empty Gemini API key is configured.

        Why: Allows the UI and evaluation scripts to warn users cleanly before
        making a network request.
        """
        return bool(self.api_key)

    def generate(self, question: str, results: list[SearchResult]) -> str:
        """Generate an answer from retrieved context chunks using Gemini.

        What: Sends the grounded prompt to `gemini-2.5-flash` and returns its text.
        Why: Keeps all LLM API error handling in one place so the UI stays clean.
        """
        if not results:
            return NOT_FOUND_RESPONSE

        if not self.has_api_key() or self._client is None:
            raise MissingAPIKeyError(
                "GEMINI_API_KEY is missing. Add it to your .env file to generate answers."
            )

        prompt = build_prompt(question=question, results=results)

        try:
            response = self._client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.1),
            )
        except Exception as exc:
            detail = str(exc)
            if "API_KEY_INVALID" in detail or "API key not valid" in detail:
                raise GenerationError(
                    "Gemini rejected the API key (API_KEY_INVALID). "
                    "Verify your key at https://aistudio.google.com/apikey "
                    "(it should start with 'AIza...' with no quotes or extra text) "
                    f"— raw error: {detail}"
                ) from exc
            raise GenerationError(
                f"Gemini API request failed: {exc}"
            ) from exc

        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            raise GenerationError(
                "Gemini returned an empty response. Please try asking again."
            )

        return answer_text
