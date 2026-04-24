from __future__ import annotations

import logging
from collections.abc import Iterator
import time
from datetime import datetime, timezone
import threading
import re

try:
    import boto3  # pyright: ignore[reportMissingImports]
except Exception:  # pragma: no cover
    boto3 = None

try:
    from botocore.config import Config as BotoConfig
except Exception:  # pragma: no cover
    BotoConfig = None

try:
    from google import genai as modern_genai
except Exception:  # pragma: no cover
    modern_genai = None

from .config import settings

logger = logging.getLogger(__name__)
FALLBACK_ANSWER = (
    "I could not find sufficient information in my legal documents to answer this. "
    "This is legal information only. Consult a licensed advocate for advice on your specific situation."
)

SIGNATURE_EXPIRED_PATTERN = re.compile(
    r"Signature expired:\s*(\d{8}T\d{6}Z)\s+is now earlier than\s+(\d{8}T\d{6}Z)",
    flags=re.IGNORECASE,
)


def _parse_aws_timestamp(value: str) -> datetime | None:
    try:
        return datetime.strptime(value, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    except Exception:
        return None


def _log_llm_result(source: str, output_text: str, used_fallback: bool, reason: str | None = None) -> None:
    output = output_text or ""
    output_len = len(output)
    if used_fallback:
        logger.warning(
            "LLM output source=%s mode=fallback reason=%s chars=%s",
            source,
            reason or "unspecified",
            output_len,
        )
    else:
        logger.info("LLM output source=%s mode=llm chars=%s", source, output_len)

    # Keep a concise copy in normal logs and full text in debug logs.
    preview = output if output_len <= 2000 else f"{output[:2000]}... [truncated]"
    logger.info("LLM output preview [%s]: %s", source, preview)
    logger.debug("LLM output full [%s]: %s", source, output)


class LLMService:
    def __init__(self) -> None:
        self.provider = settings.llm_provider.strip().lower()
        self.available = False
        self.client = None
        self.mode = "none"
        self._bedrock_block_lock = threading.Lock()
        self._bedrock_block_until = 0.0
        self._bedrock_block_reason = ""

        if self.provider == "bedrock":
            self._init_bedrock()
        elif self.provider == "gemini":
            self._init_gemini()
        else:
            logger.warning("Unsupported LLM provider '%s'.", self.provider)

    def _init_bedrock(self) -> None:
        if boto3 is None:
            logger.warning("boto3 is not available in the active Python environment.")
            return

        try:
            client_kwargs: dict[str, str] = {"region_name": settings.aws_region}
            if settings.aws_access_key_id and settings.aws_secret_access_key:
                client_kwargs["aws_access_key_id"] = settings.aws_access_key_id
                client_kwargs["aws_secret_access_key"] = settings.aws_secret_access_key

            if BotoConfig is not None:
                client_kwargs["config"] = BotoConfig(
                    connect_timeout=settings.bedrock_connect_timeout_seconds,
                    read_timeout=settings.bedrock_read_timeout_seconds,
                    retries={"max_attempts": settings.bedrock_retry_attempts, "mode": "standard"},
                )

            self.client = boto3.client("bedrock-runtime", **client_kwargs)
            self.available = True
            self.mode = "bedrock"
            logger.info(
                "LLM initialized: provider=bedrock model=%s region=%s connect_timeout=%ss read_timeout=%ss retry_attempts=%s",
                settings.bedrock_model_id,
                settings.aws_region,
                settings.bedrock_connect_timeout_seconds,
                settings.bedrock_read_timeout_seconds,
                settings.bedrock_retry_attempts,
            )
        except Exception:
            logger.exception("Bedrock init failed.")
            self.available = False
            self.client = None
            self.mode = "none"

    def _is_bedrock_temporarily_blocked(self) -> tuple[bool, str]:
        with self._bedrock_block_lock:
            remaining = self._bedrock_block_until - time.time()
            if remaining > 0:
                reason = self._bedrock_block_reason or "bedrock temporarily disabled"
                return True, f"{reason}; retry in {int(remaining)}s"

            self._bedrock_block_until = 0.0
            self._bedrock_block_reason = ""
            return False, ""

    def _mark_bedrock_clock_skew(self, error_text: str) -> str:
        signed_ts = ""
        server_ts = ""
        skew_seconds = None

        match = SIGNATURE_EXPIRED_PATTERN.search(error_text)
        if match:
            signed_ts = match.group(1)
            server_ts = match.group(2)
            signed_dt = _parse_aws_timestamp(signed_ts)
            server_dt = _parse_aws_timestamp(server_ts)
            if signed_dt and server_dt:
                skew_seconds = int((server_dt - signed_dt).total_seconds())

        cooldown_seconds = max(60, settings.bedrock_clock_skew_cooldown_seconds)
        with self._bedrock_block_lock:
            self._bedrock_block_until = time.time() + cooldown_seconds

            if skew_seconds is not None:
                self._bedrock_block_reason = f"bedrock clock skew detected ({skew_seconds}s)"
            else:
                self._bedrock_block_reason = "bedrock clock skew detected"

        if signed_ts and server_ts:
            logger.error(
                "Bedrock signature rejected due to clock skew. signed_ts=%s server_ts=%s. "
                "Synchronize system clock (Windows Time/NTP) and renew temporary AWS credentials if applicable.",
                signed_ts,
                server_ts,
            )
        else:
            logger.error(
                "Bedrock signature rejected due to clock skew. Synchronize system clock (Windows Time/NTP) "
                "and renew temporary AWS credentials if applicable.",
            )

        blocked, reason = self._is_bedrock_temporarily_blocked()
        if blocked:
            return reason
        return "bedrock clock skew detected"

    def _classify_bedrock_exception(self, exc: Exception) -> str | None:
        response = getattr(exc, "response", None)
        error_code = ""
        error_message = str(exc)

        if isinstance(response, dict):
            error = response.get("Error", {})
            if isinstance(error, dict):
                error_code = str(error.get("Code", ""))
                error_message = str(error.get("Message", error_message))

        combined = f"{error_code} {error_message}".lower()
        if "invalidsignatureexception" in combined and "signature expired" in combined:
            return self._mark_bedrock_clock_skew(str(exc))

        return None

    def _init_gemini(self) -> None:
        if not settings.gemini_api_key:
            logger.warning("Gemini provider selected but GEMINI_API_KEY is not configured.")
            return

        try:
            if modern_genai is not None:
                self.client = modern_genai.Client(api_key=settings.gemini_api_key)
                self.available = True
                self.mode = "gemini-modern"
                logger.info("LLM initialized: provider=gemini model=%s", settings.gemini_model)
                return

            import google.generativeai as legacy_genai  # type: ignore

            legacy_genai.configure(api_key=settings.gemini_api_key)
            self.client = legacy_genai.GenerativeModel(settings.gemini_model)
            self.available = True
            self.mode = "gemini-legacy"
            logger.info("LLM initialized: provider=gemini-legacy model=%s", settings.gemini_model)
        except Exception:
            logger.exception("Gemini init failed.")
            self.available = False
            self.client = None
            self.mode = "none"

    def invoke(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None) -> str:
        if not self.available or self.client is None:
            _log_llm_result(
                source=f"{self.provider or 'unknown'}:{self.mode}",
                output_text=FALLBACK_ANSWER,
                used_fallback=True,
                reason="client unavailable",
            )
            return FALLBACK_ANSWER

        requested_max_tokens = max(1, int(max_tokens or settings.llm_max_tokens))

        if self.mode == "bedrock":
            blocked, reason = self._is_bedrock_temporarily_blocked()
            if blocked:
                _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason=reason)
                return FALLBACK_ANSWER

            local_attempts = 2
            for attempt in range(1, local_attempts + 1):
                try:
                    response = self.client.converse(
                        modelId=settings.bedrock_model_id,
                        system=[{"text": system_prompt}],
                        messages=[
                            {
                                "role": "user",
                                "content": [{"text": user_prompt}],
                            }
                        ],
                        inferenceConfig={
                            "temperature": settings.llm_temperature,
                            "maxTokens": requested_max_tokens,
                        },
                    )
                    chunks: list[str] = []
                    for item in response.get("output", {}).get("message", {}).get("content", []):
                        text = item.get("text")
                        if text:
                            chunks.append(text)
                    text = "".join(chunks).strip()
                    if text:
                        _log_llm_result("bedrock", text, used_fallback=False)
                        return text

                    _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason="empty model output")
                    return FALLBACK_ANSWER
                except Exception as exc:
                    classified_reason = self._classify_bedrock_exception(exc)
                    if classified_reason:
                        _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason=classified_reason)
                        return FALLBACK_ANSWER

                    if attempt < local_attempts:
                        logger.warning(
                            "Bedrock converse attempt %s/%s failed (%s). Retrying once...",
                            attempt,
                            local_attempts,
                            type(exc).__name__,
                        )
                        time.sleep(0.35)
                        continue
                    logger.exception("Bedrock converse invoke failed.")
                    _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason="bedrock exception")
                    return FALLBACK_ANSWER

        prompt = f"{system_prompt}\n\nUser Question:\n{user_prompt}"
        try:
            if self.mode == "gemini-modern":
                resp = self.client.models.generate_content(model=settings.gemini_model, contents=prompt)
                text = str(getattr(resp, "text", "")).strip()
                if text:
                    _log_llm_result("gemini-modern", text, used_fallback=False)
                    return text
                _log_llm_result("gemini-modern", FALLBACK_ANSWER, used_fallback=True, reason="empty model output")
                return FALLBACK_ANSWER

            resp = self.client.generate_content(prompt)
            text = str(getattr(resp, "text", "")).strip()
            if text:
                _log_llm_result("gemini-legacy", text, used_fallback=False)
                return text
            _log_llm_result("gemini-legacy", FALLBACK_ANSWER, used_fallback=True, reason="empty model output")
            return FALLBACK_ANSWER
        except Exception:
            logger.exception("Gemini invoke failed.")
            _log_llm_result(f"{self.provider}:{self.mode}", FALLBACK_ANSWER, used_fallback=True, reason="gemini exception")
            return FALLBACK_ANSWER

    def invoke_stream(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None) -> Iterator[str]:
        if not self.available or self.client is None:
            _log_llm_result(
                source=f"{self.provider or 'unknown'}:{self.mode}",
                output_text=FALLBACK_ANSWER,
                used_fallback=True,
                reason="client unavailable",
            )
            yield FALLBACK_ANSWER
            return

        if self.mode != "bedrock":
            yield self.invoke(system_prompt, user_prompt, max_tokens=max_tokens)
            return

        requested_max_tokens = max(1, int(max_tokens or settings.llm_max_tokens))

        blocked, reason = self._is_bedrock_temporarily_blocked()
        if blocked:
            _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason=reason)
            yield FALLBACK_ANSWER
            return

        try:
            response = self.client.converse_stream(
                modelId=settings.bedrock_model_id,
                system=[{"text": system_prompt}],
                messages=[
                    {
                        "role": "user",
                        "content": [{"text": user_prompt}],
                    }
                ],
                inferenceConfig={
                    "temperature": settings.llm_temperature,
                    "maxTokens": requested_max_tokens,
                },
            )
            for event in response.get("stream", []):
                delta = event.get("contentBlockDelta", {}).get("delta", {}).get("text", "")
                if delta:
                    yield delta
        except Exception as exc:
            classified_reason = self._classify_bedrock_exception(exc)
            if classified_reason:
                _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason=classified_reason)
                yield FALLBACK_ANSWER
                return

            logger.exception("Bedrock converse stream invoke failed.")
            _log_llm_result("bedrock", FALLBACK_ANSWER, used_fallback=True, reason="bedrock stream exception")
            yield FALLBACK_ANSWER


llm_service = LLMService()
