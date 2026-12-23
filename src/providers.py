
import os
import time
import httpx

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APITimeoutError,
    APIConnectionError,
    RateLimitError,
    AuthenticationError,
    APIStatusError,
)

load_dotenv()

# =========================================================
# PROVIDER CONFIGURATION
# =========================================================

PROVIDERS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model_env": "GEMINI_MODEL",
        "default_model": "gemini-2.5-flash-lite",
        "timeout": 45.0,
    },

    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key_env": "NVIDIA_API_KEY",
        "model_env": "NVIDIA_MODEL",
        "default_model": "nvidia/nemotron-3.5-bolt-e4b",
        "timeout": 45.0,
    },

    "ollama": {
        "base_url": os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434/v1"
        ),
        "key_env": None,
        "model_env": "OLLAMA_MODEL",
        "default_model": "qwen3:4b-instruct",
        "timeout": 60.0,
    },
}

# Primary provider followed by fallback providers.
FALLBACK_ORDER = {
    "gemini": ["nvidia", "ollama"],
    "nvidia": ["gemini", "ollama"],
    "ollama": ["gemini", "nvidia"],
}

MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "700"))


# =========================================================
# PROVIDER SELECTION
# =========================================================

def provider_choices():
    return list(PROVIDERS.keys())


# =========================================================
# CLIENT INITIALIZATION
# =========================================================

def get_client(provider: str):

    provider = provider.lower().strip()

    if provider not in PROVIDERS:
        raise ValueError(
            f"Unsupported provider: {provider}. "
            f"Available: {provider_choices()}"
        )

    config = PROVIDERS[provider]

    if provider == "ollama":
        api_key = os.getenv("OLLAMA_API_KEY", "ollama")
    else:
        api_key = os.getenv(config["key_env"])

        if not api_key:
            raise ValueError(
                f"Missing {config['key_env']}."
            )

    model = os.getenv(
        config["model_env"],
        config["default_model"]
    )

    timeout = httpx.Timeout(
        connect=10.0,
        read=config["timeout"],
        write=20.0,
        pool=10.0,
    )

    client = OpenAI(
        base_url=config["base_url"],
        api_key=api_key,
        timeout=timeout,
        max_retries=0,  # No hidden SDK retries
    )

    return client, model


# =========================================================
# SINGLE PROVIDER REQUEST
# =========================================================

def _call_provider(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float,
    max_tokens: int,
):
    """Make exactly one request to one provider."""

    client, model = get_client(provider)

    print(
        f"[LLM] Calling {provider} | "
        f"Model: {model}"
    )

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )

    content = response.choices[0].message.content

    if not content or not content.strip():
        raise RuntimeError(
            f"{provider} returned an empty response."
        )

    return content.strip()


# =========================================================
# TRANSIENT ERROR DETECTION
# =========================================================

def _is_transient_error(exc):

    if isinstance(
        exc,
        (
            APITimeoutError,
            APIConnectionError,
            RateLimitError,
        ),
    ):
        return True

    if isinstance(exc, APIStatusError):
        return exc.status_code in (
            408, 409, 429, 500, 502, 503, 504
        )

    return False


# =========================================================
# MULTI-PROVIDER CHAT WITH AUTOMATIC FALLBACK
# =========================================================

def chat(
    provider: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.0,
    max_tokens: int = None,
):
    """
    Gemini -> NVIDIA -> Ollama fallback.

    Each provider receives only one attempt.
    Fallback is used for transient errors or missing
    provider credentials.
    """

    provider = provider.lower().strip()

    if provider not in PROVIDERS:
        raise ValueError(
            f"Unsupported provider: {provider}"
        )

    token_limit = max_tokens or MAX_TOKENS

    providers_to_try = [
        provider,
        *FALLBACK_ORDER[provider],
    ]

    failures = []

    for current_provider in providers_to_try:

        try:
            result = _call_provider(
                provider=current_provider,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=token_limit,
            )

            print(
                f"[LLM SUCCESS] Response generated by "
                f"{current_provider}"
            )

            return result

        except ValueError as exc:
            # Missing API key or configuration.
            print(
                f"[LLM CONFIG] {current_provider}: {exc}"
            )
            failures.append(
                f"{current_provider}: {exc}"
            )
            continue

        except AuthenticationError as exc:
            # Invalid credentials: do not retry this provider.
            print(
                f"[LLM AUTH ERROR] {current_provider}"
            )
            raise RuntimeError(
                f"{current_provider} authentication failed. "
                "Check its API key."
            ) from exc

        except Exception as exc:

            if _is_transient_error(exc):

                print(
                    f"[LLM FALLBACK] {current_provider} failed: "
                    f"{type(exc).__name__}"
                )

                failures.append(
                    f"{current_provider}: "
                    f"{type(exc).__name__}"
                )

                continue

            if isinstance(exc, APIStatusError):
                raise RuntimeError(
                    f"{current_provider} returned HTTP "
                    f"{exc.status_code}: {exc.message}"
                ) from exc

            raise RuntimeError(
                f"{current_provider} failed: {exc}"
            ) from exc

    raise RuntimeError(
        "All configured LLM providers failed. "
        + " | ".join(failures)
    )


# =========================================================
# PROVIDER HEALTH CHECK
# =========================================================

def test_provider(provider: str):
    """
    Test a provider directly without automatic fallback.
    """

    try:
        result = _call_provider(
            provider=provider,
            system_prompt="You are a helpful assistant.",
            user_prompt="Reply with exactly: CONNECTION SUCCESSFUL",
            temperature=0.0,
            max_tokens=30,
        )

        return {
            "provider": provider,
            "status": "success",
            "response": result,
        }

    except Exception as exc:

        return {
            "provider": provider,
            "status": "failed",
            "error": str(exc),
        }
