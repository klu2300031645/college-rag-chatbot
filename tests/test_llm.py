import httpx
import groq
import pytest

from src.llm import GroqLLM, LLMError


def _status_error(cls, code):
    req = httpx.Request("POST", "https://api.groq.com/x")
    return cls("boom", response=httpx.Response(code, request=req), body=None)


class _Client:
    def __init__(self, exc=None, content="Answer"):
        self.exc, self.content = exc, content
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        if self.exc:
            raise self.exc
        msg = type("M", (), {"content": self.content})
        return type("R", (), {"choices": [type("C", (), {"message": msg})]})


def _llm(client):
    llm = GroqLLM(api_key="gsk_test_secret_123", model="llama-test")
    llm._client = client
    return llm


def test_missing_api_key_gives_setup_instructions():
    with pytest.raises(LLMError, match=".env"):
        GroqLLM(api_key="").generate("q", [])


def test_placeholder_key_is_treated_as_missing():
    assert not GroqLLM(api_key="your_groq_api_key_here").configured


@pytest.mark.parametrize(
    "exc, expected",
    [
        (_status_error(groq.AuthenticationError, 401), "API key"),
        (_status_error(groq.RateLimitError, 429), "rate limit"),
        (_status_error(groq.NotFoundError, 404), "model"),
        (_status_error(groq.BadRequestError, 400), "model"),
        (_status_error(groq.InternalServerError, 500), "HTTP 500"),
        (groq.APIConnectionError(request=httpx.Request("POST", "https://api.groq.com")), "internet"),
        (groq.APITimeoutError(request=httpx.Request("POST", "https://api.groq.com")), "timed out"),
    ],
)
def test_groq_errors_become_friendly_messages_without_leaking_the_key(exc, expected):
    with pytest.raises(LLMError) as info:
        _llm(_Client(exc)).generate("q", [])
    assert expected.lower() in str(info.value).lower()
    assert "gsk_test_secret_123" not in str(info.value)


def test_generate_uses_zero_temperature_and_configured_model():
    client = _Client(content="  Hello  ")
    assert _llm(client).generate("q", []) == "Hello"
    assert client.kwargs["temperature"] == 0.0
    assert client.kwargs["model"] == "llama-test"


def test_empty_completion_is_an_error():
    with pytest.raises(LLMError, match="empty"):
        _llm(_Client(content="")).generate("q", [])
