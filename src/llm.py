"""STEP 6/7 - Groq (Llama) answer generation, strictly grounded in the retrieved context."""
from __future__ import annotations

from typing import Protocol, Sequence

from config import SYSTEM_PROMPT, get_settings
from src.retriever import RetrievedChunk


class LLMError(Exception):
    """Raised with a message that is safe to show to the user (never contains the API key)."""


class LLMProtocol(Protocol):
    model: str

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> str: ...


def format_context(chunks: Sequence[RetrievedChunk]) -> str:
    blocks = []
    for c in chunks:
        d = c.document
        blocks.append(f"[Source: {d.doc_id} | Category: {d.category}]\n{d.text}")
    return "\n\n".join(blocks)


def build_messages(question: str, chunks: Sequence[RetrievedChunk]) -> list[dict]:
    """Only the system prompt, the retrieved context and the question are ever sent."""
    system = f"{SYSTEM_PROMPT}\n\nRetrieved context:\n{format_context(chunks)}"
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question.strip()},
    ]


class GroqLLM:
    def __init__(self, api_key: str | None = None, model: str | None = None, timeout: float = 30.0):
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.groq_api_key).strip()
        self.model = (model or settings.groq_model).strip()
        self.timeout = timeout
        self._client = None

    @property
    def configured(self) -> bool:
        return bool(self.api_key) and self.api_key != "your_groq_api_key_here"

    def _get_client(self):
        if not self.configured:
            raise LLMError(
                "GROQ_API_KEY is missing. Copy .env.example to .env, paste your key from "
                "https://console.groq.com/keys, then restart the app."
            )
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:
                raise LLMError("The 'groq' package is not installed. Run: pip install -r requirements.txt") from exc
            self._client = Groq(api_key=self.api_key, timeout=self.timeout, max_retries=2)
        return self._client

    def _translate_error(self, exc: Exception) -> LLMError:
        import groq

        if isinstance(exc, groq.AuthenticationError):
            return LLMError("Groq rejected the API key. Check GROQ_API_KEY in your .env file.")
        if isinstance(exc, groq.PermissionDeniedError):
            return LLMError(f"Your Groq account is not allowed to use model '{self.model}'.")
        if isinstance(exc, groq.RateLimitError):
            return LLMError("Groq rate limit reached. Wait a minute and try again, or pick a smaller model.")
        if isinstance(exc, groq.APITimeoutError):
            return LLMError("The Groq request timed out. Please try again.")
        if isinstance(exc, groq.APIConnectionError):
            return LLMError("Could not reach Groq. Check your internet connection.")
        if isinstance(exc, (groq.NotFoundError, groq.BadRequestError)):
            return LLMError(
                f"Groq could not use model '{self.model}' (it may be retired or misspelt). "
                "Choose another model in the sidebar or set GROQ_MODEL in .env."
            )
        if isinstance(exc, groq.APIStatusError):
            return LLMError(f"Groq returned an error (HTTP {exc.status_code}). Please try again.")
        return LLMError(f"Unexpected error while calling Groq: {type(exc).__name__}.")

    def generate(self, question: str, chunks: Sequence[RetrievedChunk]) -> str:
        client = self._get_client()
        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=build_messages(question, chunks),
                temperature=0.0,
                max_tokens=500,
            )
        except Exception as exc:
            raise self._translate_error(exc) from exc
        content = (response.choices[0].message.content or "").strip()
        if not content:
            raise LLMError("Groq returned an empty answer. Please try again.")
        return content

    def list_models(self) -> list[str]:
        """Ask Groq which Llama models are currently available to this key."""
        client = self._get_client()
        try:
            models = client.models.list()
        except Exception as exc:
            raise self._translate_error(exc) from exc
        ids = sorted({m.id for m in models.data if "llama" in m.id.lower() and "guard" not in m.id.lower()})
        return ids
