from __future__ import annotations

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[1] / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Legal RAG Chatbot"
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    app_log_level: str = "INFO"

    backend_dir: Path = Path(__file__).resolve().parents[1]
    project_root: Path = Path(__file__).resolve().parents[2]
    data_dir: Path = Path(__file__).resolve().parents[2] / "Data"
    laws_dir_name: str = "Laws"
    judgements_dir_name: str = "Judgements"

    storage_dir: Path = Path(__file__).resolve().parents[1] / "storage"
    registry_db_path: Path = Path(__file__).resolve().parents[1] / "storage" / "ingestion_registry.db"
    audit_log_path: Path = Path(__file__).resolve().parents[1] / "storage" / "audit" / "ingestion_events.jsonl"

    embedding_model_name: str = "joelito/legal-xlm-roberta-base"
    embedding_dimension: int = 768
    embedding_device: str = Field(default="auto", validation_alias="EMBEDDING_DEVICE")
    embedding_batch_size: int = Field(default=32, validation_alias="EMBEDDING_BATCH_SIZE")
    hf_token: str | None = Field(default=None, validation_alias="HF_TOKEN")
    hf_home: str | None = Field(default=None, validation_alias="HF_HOME")

    llm_provider: str = Field(default="bedrock", validation_alias="LLM_PROVIDER")

    aws_access_key_id: str | None = Field(default=None, validation_alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str | None = Field(default=None, validation_alias="AWS_SECRET_ACCESS_KEY")
    aws_region: str = Field(default="us-east-1", validation_alias="AWS_REGION")
    bedrock_model_id: str = Field(
        default="deepseek.v3.2",
        validation_alias="BEDROCK_MODEL_ID",
    )
    bedrock_connect_timeout_seconds: int = Field(
        default=10,
        validation_alias="BEDROCK_CONNECT_TIMEOUT_SECONDS",
    )
    bedrock_read_timeout_seconds: int = Field(
        default=240,
        validation_alias="BEDROCK_READ_TIMEOUT_SECONDS",
    )
    bedrock_retry_attempts: int = Field(
        default=3,
        validation_alias="BEDROCK_RETRY_ATTEMPTS",
    )
    bedrock_clock_skew_cooldown_seconds: int = Field(
        default=300,
        validation_alias="BEDROCK_CLOCK_SKEW_COOLDOWN_SECONDS",
    )

    llm_temperature: float = Field(default=0.2, validation_alias="LLM_TEMPERATURE")
    llm_max_tokens: int = Field(default=1024, validation_alias="LLM_MAX_TOKENS")
    petition_draft_max_tokens: int = Field(default=3072, validation_alias="PETITION_DRAFT_MAX_TOKENS")
    petition_section_max_tokens: int = Field(default=1400, validation_alias="PETITION_SECTION_MAX_TOKENS")
    petition_section_parallelism: int = Field(default=5, validation_alias="PETITION_SECTION_PARALLELISM")

    chroma_persist_dir: Path = Field(
        default=Path(__file__).resolve().parents[1] / "storage" / "chroma",
        validation_alias="CHROMA_PERSIST_DIR",
    )
    chroma_collection_name: str = Field(default="legal-docs", validation_alias="CHROMA_COLLECTION_NAME")

    gemini_api_key: str | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-1.5-flash", validation_alias="GEMINI_MODEL")

    voice_chat_enabled: bool = Field(default=True, validation_alias="VOICE_CHAT_ENABLED")
    voice_stt_model: str = Field(default="base", validation_alias="VOICE_STT_MODEL")
    voice_tts_provider: str = Field(default="edge", validation_alias="VOICE_TTS_PROVIDER")
    voice_tts_voice_name: str = Field(default="en-IN-NeerjaNeural", validation_alias="VOICE_TTS_VOICE_NAME")
    voice_tts_voice_name_hi: str = Field(default="hi-IN-SwaraNeural", validation_alias="VOICE_TTS_VOICE_NAME_HI")
    voice_tts_rate_pct: str = Field(default="+0%", validation_alias="VOICE_TTS_RATE_PCT")
    voice_tts_pitch_hz: str = Field(default="+0Hz", validation_alias="VOICE_TTS_PITCH_HZ")
    voice_tts_rate: int = Field(default=175, validation_alias="VOICE_TTS_RATE")
    voice_tts_volume: float = Field(default=1.0, validation_alias="VOICE_TTS_VOLUME")
    voice_tts_voice_id: str | None = Field(default=None, validation_alias="VOICE_TTS_VOICE_ID")
    voice_tts_prefer_indian_female: bool = Field(default=True, validation_alias="VOICE_TTS_PREFER_INDIAN_FEMALE")
    voice_max_audio_bytes: int = Field(default=8_000_000, validation_alias="VOICE_MAX_AUDIO_BYTES")
    voice_max_chunk_bytes: int = Field(default=700_000, validation_alias="VOICE_MAX_CHUNK_BYTES")

    retrieval_k: int = 6
    retrieval_fetch_k: int = 20

    max_chunk_tokens: int = 1024
    chunk_overlap_tokens: int = 205

    session_memory_ttl_minutes: int = 240

    @property
    def laws_dir(self) -> Path:
        return self.data_dir / self.laws_dir_name

    @property
    def judgements_dir(self) -> Path:
        return self.data_dir / self.judgements_dir_name


settings = Settings()
settings.storage_dir.mkdir(parents=True, exist_ok=True)
settings.audit_log_path.parent.mkdir(parents=True, exist_ok=True)
