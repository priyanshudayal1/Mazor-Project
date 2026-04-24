from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
from dataclasses import asdict

from app.config import settings
from app.embeddings import _resolve_embedding_device
from app.ingestion import run_ingestion

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _configure_logging(level_name: str) -> None:
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(threadName)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    # Keep ingestion logs readable by suppressing verbose dependency HTTP chatter.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)


def _log_ingestion_readiness() -> None:
    logger = logging.getLogger("scripts.ingest")
    logger.info("Ingestion readiness check started")
    logger.info("Python: %s", sys.version.split(" ")[0])
    logger.info("Platform: %s", platform.platform())
    logger.info("Configured embedding model: %s", settings.embedding_model_name)
    logger.info("Configured EMBEDDING_DEVICE: %s", settings.embedding_device)
    logger.info("Configured EMBEDDING_BATCH_SIZE: %s", settings.embedding_batch_size)

    if torch is None:
        logger.warning("PyTorch import failed; embeddings will run on CPU")
    else:
        logger.info("Torch version: %s", torch.__version__)
        logger.info("Torch CUDA build: %s", torch.version.cuda)
        cuda_available = torch.cuda.is_available()
        logger.info("CUDA available: %s", cuda_available)
        logger.info("CUDA device count: %s", torch.cuda.device_count())
        if cuda_available and torch.cuda.device_count() > 0:
            logger.info("CUDA device[0]: %s", torch.cuda.get_device_name(0))

    resolved = _resolve_embedding_device()
    logger.info("Resolved embedding device: %s", resolved)

    if settings.embedding_device.strip().lower() == "cuda" and resolved != "cuda":
        logger.warning("EMBEDDING_DEVICE is 'cuda' but CUDA is not ready. Falling back to CPU.")

    logger.info("Ingestion readiness check finished")


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental ingestion for legal PDFs")
    parser.add_argument(
        "--mode",
        choices=["scan-only", "ingest-new", "reingest-changed", "retry-failed", "full-rebuild"],
        default="ingest-new",
    )
    parser.add_argument("--force-rebuild", action="store_true", help="Required with full-rebuild")
    parser.add_argument("--reset-first", action="store_true", help="Clear previous registry and local Chroma collection before ingesting")
    parser.add_argument("--workers", type=int, default=4, help="Number of ingestion worker threads (default: 4)")
    parser.add_argument(
        "--readiness-check",
        action="store_true",
        help="Print ingestion runtime/device diagnostics and exit without running ingestion",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Log level for realtime progress output (default: INFO)",
    )
    args = parser.parse_args()
    _configure_logging(args.log_level)

    _log_ingestion_readiness()
    if args.readiness_check:
        return

    result = run_ingestion(args.mode, args.force_rebuild, args.reset_first, args.workers)
    print(json.dumps(asdict(result), ensure_ascii=True, default=str, indent=2))


if __name__ == "__main__":
    main()
