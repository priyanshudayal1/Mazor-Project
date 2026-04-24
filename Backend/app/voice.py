from __future__ import annotations

import asyncio
import logging
import os
import tempfile
from threading import Lock, Thread
from typing import Awaitable, Callable, TypeVar

from .config import settings

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

try:
    from faster_whisper import WhisperModel
except Exception:  # pragma: no cover
    WhisperModel = None

try:
    import pyttsx3
except Exception:  # pragma: no cover
    pyttsx3 = None

try:
    import edge_tts
except Exception:  # pragma: no cover
    edge_tts = None


class VoiceService:
    def __init__(self) -> None:
        self._tts_lock = Lock()
        self.whisper_model = self._init_whisper_model()
        self.available = self.whisper_model is not None and (edge_tts is not None or pyttsx3 is not None)

        if not settings.voice_chat_enabled:
            logger.info("Voice chat is disabled via VOICE_CHAT_ENABLED.")
        elif self.whisper_model is None:
            logger.warning("Voice chat enabled but faster-whisper is unavailable.")
        elif edge_tts is None and pyttsx3 is None:
            logger.warning("Voice chat enabled but no TTS backend is available (edge_tts/pyttsx3).")

    @staticmethod
    def _init_whisper_model() -> WhisperModel | None:
        if WhisperModel is None:
            return None
        try:
            return WhisperModel(settings.voice_stt_model, device="cpu", compute_type="int8")
        except Exception:
            logger.exception("Failed to initialize Whisper model '%s'.", settings.voice_stt_model)
            return None

    def transcribe_audio(self, audio_bytes: bytes, mime_type: str) -> str:
        if self.whisper_model is None:
            raise RuntimeError("Voice transcription service is unavailable.")

        suffix = self._mime_to_suffix(mime_type)
        with tempfile.NamedTemporaryFile(suffix=f".{suffix}", delete=False) as tmp_file:
            tmp_file.write(audio_bytes)
            input_path = tmp_file.name

        try:
            segments, _ = self.whisper_model.transcribe(input_path, beam_size=1, vad_filter=True)
            text = " ".join(segment.text.strip() for segment in segments if segment.text).strip()
            return text
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)

    def synthesize_speech(self, text: str, language_hint: str | None = None) -> tuple[bytes, str]:
        normalized_hint = (language_hint or "").strip().lower()
        wants_hindi = normalized_hint.startswith("hi")
        provider = settings.voice_tts_provider.lower().strip()
        logger.info(
            "TTS synth start provider=%s language_hint=%s wants_hindi=%s text_chars=%s",
            provider,
            language_hint,
            wants_hindi,
            len(text),
        )

        # In Hindi mode, prefer edge voices first because pyttsx3 often lacks true Hindi voices.
        if wants_hindi and edge_tts is not None:
            try:
                logger.debug("Trying Hindi-first Edge TTS path.")
                return self._synthesize_speech_edge(text, language_hint)
            except Exception:
                logger.exception("Edge Hindi TTS failed, trying local fallback.")

        # If provider is explicitly edge and available, use it.
        if provider == "edge" and edge_tts is not None:
            logger.debug("Using configured Edge TTS provider path.")
            return self._synthesize_speech_edge(text, language_hint)

        # Fallback to local system TTS.
        if pyttsx3 is not None:
            logger.debug("Falling back to pyttsx3 TTS path.")
            return self._synthesize_speech_pyttsx3(text, language_hint)

        # If edge provider is requested but unavailable, try it once more only when pyttsx3 is missing.
        if edge_tts is not None:
            logger.debug("Using late Edge fallback path.")
            return self._synthesize_speech_edge(text, language_hint)

        raise RuntimeError("Voice synthesis service is unavailable.")

    def _synthesize_speech_edge(self, text: str, language_hint: str | None = None) -> tuple[bytes, str]:
        if edge_tts is None:
            raise RuntimeError("Edge TTS backend is unavailable.")

        voices_to_try = self._edge_voice_candidates(language_hint)
        last_error: Exception | None = None

        for voice_name in voices_to_try:
            logger.debug("Trying Edge voice=%s language_hint=%s", voice_name, language_hint)
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp_file:
                output_path = tmp_file.name

            async def _run() -> None:
                communicate = edge_tts.Communicate(
                    text=text,
                    voice=voice_name,
                    rate=settings.voice_tts_rate_pct,
                    volume="+0%",
                    pitch=settings.voice_tts_pitch_hz,
                )
                await communicate.save(output_path)

            try:
                self._run_async_callable_sync(_run)
                with open(output_path, "rb") as audio_file:
                    logger.info("Edge TTS success voice=%s", voice_name)
                    return audio_file.read(), "audio/mpeg"
            except Exception as exc:
                last_error = exc
                logger.warning("Edge TTS voice failed: %s", voice_name)
            finally:
                if os.path.exists(output_path):
                    os.remove(output_path)

        if last_error is not None:
            raise last_error
        raise RuntimeError("No Edge TTS voices available for synthesis.")

    @staticmethod
    def _run_async_callable_sync(async_callable: Callable[[], Awaitable[_T]]) -> _T:
        """Run an async callable from sync code, even if a loop is already running."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(async_callable())

        result: dict[str, _T] = {}
        error: list[BaseException] = []

        def _thread_target() -> None:
            try:
                result["value"] = asyncio.run(async_callable())
            except BaseException as exc:  # pragma: no cover - defensive thread bridge
                error.append(exc)

        worker = Thread(target=_thread_target, daemon=True)
        worker.start()
        worker.join()

        if error:
            raise error[0]
        return result["value"]

    def _edge_voice_candidates(self, language_hint: str | None) -> list[str]:
        normalized = (language_hint or "").strip().lower()
        wants_hindi = normalized.startswith("hi")

        candidates: list[str] = []
        if wants_hindi:
            configured_hi = (settings.voice_tts_voice_name_hi or "").strip()
            if configured_hi.lower().startswith("hi-"):
                candidates.append(configured_hi)
            # Strong fallback chain for Hindi voices.
            candidates.extend([
                "hi-IN-SwaraNeural",
                "hi-IN-MadhurNeural",
            ])
        else:
            configured_en = (settings.voice_tts_voice_name or "").strip()
            if configured_en:
                candidates.append(configured_en)
            candidates.extend([
                "en-IN-NeerjaNeural",
                "en-IN-PrabhatNeural",
            ])

        # Keep order while deduplicating.
        out: list[str] = []
        seen: set[str] = set()
        for voice in candidates:
            key = voice.strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(voice)
        return out

    def _pick_edge_voice_name(self, language_hint: str | None) -> str:
        normalized = (language_hint or "").strip().lower()
        if normalized.startswith("hi"):
            return settings.voice_tts_voice_name_hi or "hi-IN-SwaraNeural"
        return settings.voice_tts_voice_name or "en-IN-NeerjaNeural"

    def _synthesize_speech_pyttsx3(self, text: str, language_hint: str | None = None) -> tuple[bytes, str]:
        if pyttsx3 is None:
            raise RuntimeError("Voice synthesis service is unavailable.")

        # pyttsx3 uses a global engine and is not thread-safe, so guard generation.
        with self._tts_lock:
            engine = pyttsx3.init()
            engine.setProperty("rate", settings.voice_tts_rate)
            engine.setProperty("volume", max(0.0, min(1.0, settings.voice_tts_volume)))
            selected_voice_id = self._pick_tts_voice_id(engine, language_hint)
            if selected_voice_id:
                engine.setProperty("voice", selected_voice_id)
                logger.info("pyttsx3 selected voice_id=%s language_hint=%s", selected_voice_id, language_hint)
            else:
                logger.warning("pyttsx3 could not determine a specific voice_id; using engine default.")

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                output_path = tmp_file.name

            try:
                engine.save_to_file(text, output_path)
                engine.runAndWait()
                with open(output_path, "rb") as audio_file:
                    return audio_file.read(), "audio/wav"
            finally:
                engine.stop()
                if os.path.exists(output_path):
                    os.remove(output_path)

    def _pick_tts_voice_id(self, engine: "pyttsx3.Engine", language_hint: str | None = None) -> str | None:
        # Explicit voice id takes priority for deterministic deployments.
        if settings.voice_tts_voice_id:
            return settings.voice_tts_voice_id

        voices = engine.getProperty("voices") or []
        if not voices:
            return None

        def _safe_text(value: object) -> str:
            if value is None:
                return ""
            if isinstance(value, (bytes, bytearray)):
                return value.decode("utf-8", errors="ignore").lower()
            return str(value).lower()

        def _voice_blob(v: object) -> str:
            name = _safe_text(getattr(v, "name", ""))
            voice_id = _safe_text(getattr(v, "id", ""))
            gender = _safe_text(getattr(v, "gender", ""))
            langs = getattr(v, "languages", []) or []
            lang_blob = " ".join(_safe_text(item) for item in langs)
            return f"{name} {voice_id} {gender} {lang_blob}".strip()

        normalized_hint = (language_hint or "").strip().lower()
        wants_hindi = normalized_hint.startswith("hi")

        if wants_hindi:
            # In Hindi mode, avoid selecting clearly English-only voices.
            for voice in voices:
                blob = _voice_blob(voice)
                if "hi" in blob or "hindi" in blob or "hi_in" in blob:
                    return getattr(voice, "id", None)

        # Prefer Indian + female sounding voices first, then any female voice.
        if settings.voice_tts_prefer_indian_female:
            for voice in voices:
                blob = _voice_blob(voice)
                language_ok = (
                    ("hi" in blob and "en" not in blob)
                    if wants_hindi
                    else ("en" in blob or "india" in blob or "indian" in blob)
                )
                if (
                    ("india" in blob or "indian" in blob or "en_in" in blob or "hi_in" in blob)
                    and language_ok
                    and ("female" in blob or "woman" in blob or "zira" in blob or "heera" in blob)
                ):
                    return getattr(voice, "id", None)

        for voice in voices:
            blob = _voice_blob(voice)
            if "female" in blob or "woman" in blob or "zira" in blob or "heera" in blob:
                return getattr(voice, "id", None)

        # Keep platform default if no better candidate is found.
        return None

    @staticmethod
    def _mime_to_suffix(mime_type: str) -> str:
        normalized = mime_type.lower().split(";")[0].strip()
        if normalized == "audio/wav":
            return "wav"
        if normalized == "audio/mpeg":
            return "mp3"
        if normalized == "audio/mp4":
            return "m4a"
        return "webm"


voice_service = VoiceService()
