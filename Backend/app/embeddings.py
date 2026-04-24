from __future__ import annotations

import logging
import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer

try:
    from transformers.utils import logging as transformers_logging
except Exception:  # pragma: no cover
    transformers_logging = None

try:
    import torch
except Exception:  # pragma: no cover
    torch = None

from .config import settings

logger = logging.getLogger(__name__)

# Hide noisy, non-fatal Transformers advisories (for example unexpected `position_ids`).
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

if transformers_logging is not None:
    transformers_logging.set_verbosity_error()


def _resolve_embedding_device() -> str:
    requested = (settings.embedding_device or "auto").strip().lower()

    if requested not in {"auto", "cpu", "cuda"}:
        logger.warning("Unknown EMBEDDING_DEVICE='%s'. Falling back to 'auto'.", requested)
        requested = "auto"

    if torch is None:
        if requested == "cuda":
            logger.warning("EMBEDDING_DEVICE=cuda requested, but PyTorch is unavailable. Using CPU.")
        logger.info("Embedding runtime: PyTorch unavailable, using CPU")
        return "cpu"

    cuda_available = torch.cuda.is_available()

    if requested == "cpu":
        logger.info("Embedding device forced to CPU via EMBEDDING_DEVICE=cpu")
        return "cpu"

    if requested == "cuda":
        if cuda_available:
            device_name = torch.cuda.get_device_name(0)
            logger.info("Embedding device forced to CUDA: %s", device_name)
            return "cuda"
        logger.warning("EMBEDDING_DEVICE=cuda requested, but CUDA is not available. Falling back to CPU.")
        return "cpu"

    if cuda_available:
        device_name = torch.cuda.get_device_name(0)
        logger.info("Embedding device auto-selected CUDA: %s", device_name)
        return "cuda"

    logger.info("Embedding device auto-selected CPU (CUDA unavailable)")
    return "cpu"


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    if settings.hf_home:
        os.environ["HF_HOME"] = settings.hf_home

    # Avoid sending an invalid Authorization header when HF_TOKEN is set but empty.
    hf_token = settings.hf_token.strip() if settings.hf_token else None
    if hf_token == "":
        hf_token = None

    device = _resolve_embedding_device()

    try:
        model = SentenceTransformer(settings.embedding_model_name, token=hf_token, device=device)
        logger.info(
            "Embedding model ready: name='%s' device='%s' batch_size=%s",
            settings.embedding_model_name,
            device,
            settings.embedding_batch_size,
        )
        return model
    except KeyboardInterrupt as exc:
        raise RuntimeError(
            "Model download was interrupted. Re-run ingestion and allow the first-time model download to finish. "
            "Set HF_TOKEN in Backend/.env for higher Hugging Face rate limits."
        ) from exc


def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    batch_size = max(1, int(settings.embedding_batch_size))
    vectors = model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return vectors.tolist()


def embed_query(text: str) -> list[float]:
    return embed_texts([text])[0]


def warm_embedding_model() -> None:
    try:
        get_embedding_model()
    except Exception:
        logger.exception("Embedding model warmup failed.")
