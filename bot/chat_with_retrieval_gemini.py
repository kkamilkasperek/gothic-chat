import os
import re
import time
from collections.abc import Callable, Iterable
from functools import lru_cache

from google import genai
from google.genai import errors, types

GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
MAX_GENERATED_TOKENS = 2_048
RETRY_DELAYS_SECONDS = (3, 5, 8)
RATE_LIMIT_BUFFER_SECONDS = 1.0
RATE_LIMIT_FALLBACK_DELAYS_SECONDS = (5.0, 15.0, 30.0, 60.0)
DEFAULT_MAX_RATE_LIMIT_RETRIES = 5
TEMPORARY_ERROR_MESSAGE = (
    "Serwer Gemini jest chwilowo przeciążony. Poczekaj kilka sekund i spróbuj "
    "ponownie — aplikacja nadal działa."
)


@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Create and retain a Gemini client for the lifetime of the process."""
    api_key = os.getenv(GEMINI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"Ustaw zmienną środowiskową {GEMINI_API_KEY_ENV} przed uruchomieniem."
        )
    return genai.Client(api_key=api_key)


def build_gemini_contents(
    messages: list[dict[str, str]],
) -> tuple[str, list[types.Content]]:
    """Convert the shared message format to Gemini contents."""
    system_messages = [
        message["content"]
        for message in messages
        if message["role"] == "system"
    ]
    contents = [
        types.Content(
            role="model" if message["role"] == "assistant" else "user",
            parts=[types.Part.from_text(text=message["content"])],
        )
        for message in messages
        if message["role"] != "system"
    ]
    return "\n\n".join(system_messages), contents


def retry_delay(attempt: int) -> int | None:
    """Return the delay before the next retry, if another retry is available."""
    if attempt >= len(RETRY_DELAYS_SECONDS):
        return None
    return RETRY_DELAYS_SECONDS[attempt]


def _error_payload(error: errors.ClientError) -> dict[str, object]:
    """Extract the inner error dictionary from a GenAI ClientError."""
    if not isinstance(error.details, dict):
        return {}
    nested = error.details.get("error")
    if isinstance(nested, dict):
        return nested
    return error.details


def is_rate_limit_error(error: errors.ClientError) -> bool:
    """Return True when the ClientError represents a 429 quota/rate limit."""
    return error.code == 429 or error.status == "RESOURCE_EXHAUSTED"


def is_daily_quota_error(error: errors.ClientError) -> bool:
    """Detect daily quota exhaustion where waiting seconds will not recover."""
    payload = _error_payload(error)
    details = payload.get("details")
    violations: list[dict[str, object]] = []
    if isinstance(details, list):
        for entry in details:
            if not isinstance(entry, dict):
                continue
            entry_type = entry.get("@type")
            if isinstance(entry_type, str) and entry_type.endswith("QuotaFailure"):
                entry_violations = entry.get("violations")
                if isinstance(entry_violations, list):
                    violations.extend(
                        violation
                        for violation in entry_violations
                        if isinstance(violation, dict)
                    )

    if violations:
        daily_markers = ("perday", "per_day", "per day", "daily")
        for violation in violations:
            quota_id = str(violation.get("quotaId", "")).lower()
            description = str(violation.get("description", "")).lower()
            if any(
                marker in quota_id or marker in description for marker in daily_markers
            ):
                return True
        return False

    message = (error.message or "").lower()
    return "per day" in message or "daily" in message


def extract_retry_delay_seconds(error: errors.ClientError) -> float | None:
    """Parse retry delay seconds from RetryInfo details or the error message."""
    candidates: list[float] = []
    payload = _error_payload(error)
    details = payload.get("details")
    if isinstance(details, list):
        for entry in details:
            if not isinstance(entry, dict):
                continue
            retry_info_delay = entry.get("retryDelay")
            if isinstance(retry_info_delay, str):
                match = re.match(r"^(\d+(?:\.\d+)?)s$", retry_info_delay.strip())
                if match:
                    candidates.append(float(match.group(1)))

    if isinstance(error.message, str):
        match = re.search(r"retry in (\d+(?:\.\d+)?)s", error.message, re.IGNORECASE)
        if match:
            candidates.append(float(match.group(1)))

    return max(candidates) if candidates else None


def rate_limit_retry_delay(error: errors.ClientError, attempt: int) -> float:
    """Compute how long to wait before retrying after a 429 rate-limit error."""
    api_delay = extract_retry_delay_seconds(error)
    if api_delay is not None:
        return api_delay + RATE_LIMIT_BUFFER_SECONDS
    index = min(attempt, len(RATE_LIMIT_FALLBACK_DELAYS_SECONDS) - 1)
    return RATE_LIMIT_FALLBACK_DELAYS_SECONDS[index]


def generate_answer(
    messages: list[dict[str, str]],
    model: str = GEMINI_MODEL,
    *,
    max_rate_limit_retries: int = DEFAULT_MAX_RATE_LIMIT_RETRIES,
    on_rate_limit_wait: Callable[[float, int, int], None] | None = None,
) -> str:
    """Generate a complete answer with Gemini without terminal output."""
    system_instruction, contents = build_gemini_contents(messages)
    server_attempts = 0
    rate_limit_attempts = 0
    while True:
        try:
            response = get_client().models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    max_output_tokens=MAX_GENERATED_TOKENS,
                ),
            )
            return response.text or ""
        except errors.ServerError:
            delay = retry_delay(server_attempts)
            server_attempts += 1
            if delay is None:
                return TEMPORARY_ERROR_MESSAGE
            time.sleep(delay)
        except errors.ClientError as error:
            if not is_rate_limit_error(error) or is_daily_quota_error(error):
                raise
            if rate_limit_attempts >= max_rate_limit_retries:
                raise
            delay = rate_limit_retry_delay(error, rate_limit_attempts)
            rate_limit_attempts += 1
            if on_rate_limit_wait is not None:
                on_rate_limit_wait(delay, rate_limit_attempts, max_rate_limit_retries)
            time.sleep(delay)


def stream_answer(messages: list[dict[str, str]]) -> str:
    """Stream a Gemini answer and return its complete text."""
    system_instruction, contents = build_gemini_contents(messages)
    server_attempts = 0
    rate_limit_attempts = 0
    while True:
        try:
            response: Iterable[types.GenerateContentResponse] = (
                get_client().models.generate_content_stream(
                    model=GEMINI_MODEL,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        max_output_tokens=MAX_GENERATED_TOKENS,
                    ),
                )
            )
            full_response = "".join(chunk.text or "" for chunk in response)
            print(full_response, end="", flush=True)
            print()
            return full_response
        except errors.ServerError:
            delay = retry_delay(server_attempts)
            server_attempts += 1
            if delay is None:
                print(TEMPORARY_ERROR_MESSAGE)
                return TEMPORARY_ERROR_MESSAGE
            time.sleep(delay)
        except errors.ClientError as error:
            if not is_rate_limit_error(error) or is_daily_quota_error(error):
                raise
            if rate_limit_attempts >= DEFAULT_MAX_RATE_LIMIT_RETRIES:
                raise
            delay = rate_limit_retry_delay(error, rate_limit_attempts)
            rate_limit_attempts += 1
            time.sleep(delay)


def main() -> None:
    """Start a terminal chat grounded in the Qdrant knowledge base."""
    from chat_with_retrieval import (
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        QDRANT_URL,
        REFUSAL,
        RETRIEVAL_LIMIT,
        build_user_prompt,
        get_device,
        retrieve_context,
    )
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    print(
        f"Starting {GEMINI_MODEL} with Qdrant retrieval "
        f"(up to {RETRIEVAL_LIMIT} chunks)."
    )
    print("Type 'exit' or 'quit' to stop.")
    print(f"Qdrant: {QDRANT_URL}, collection: {COLLECTION_NAME}")

    qdrant = QdrantClient(url=QDRANT_URL)
    embedding_model = SentenceTransformer(EMBEDDING_MODEL, device=get_device())
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                "Jesteś pomocnym asystentem poświęconym wyłącznie serii gier Gothic. "
                f"Na pytania spoza Gothic odpowiadasz dokładnie: „{REFUSAL}” "
                "i niczym więcej. Odpowiadasz po polsku, bez wstępów, "
                "i opierasz się na dostarczonym kontekście."
            ),
        }
    ]

    while True:
        try:
            question = input("\nTy: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nZamykanie...")
            return

        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue

        context = retrieve_context(question, qdrant, embedding_model)
        messages.append(
            {"role": "user", "content": build_user_prompt(question, context)}
        )

        print("\nAI: ", end="", flush=True)
        answer = stream_answer(messages)
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
