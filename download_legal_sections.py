import argparse
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3

# S3 Configuration
BUCKET_NAME = "ragbareacttestings3vector"
REGION = "us-east-1"

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
AWS_SESSION_TOKEN = os.getenv("AWS_SESSION_TOKEN")

# Target directory
TARGET_DIR = Path(__file__).parent / "Data" / "Laws"
TARGET_DIR.mkdir(parents=True, exist_ok=True)

LOGGER = logging.getLogger("s3_downloader")


def _configure_logging(level_name):
    log_level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)s | %(threadName)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )


def _parse_file_count(file_count_arg):
    if file_count_arg.lower() == "all":
        return None

    count = int(file_count_arg)
    if count <= 0:
        raise ValueError("--files must be a positive integer or 'all'.")
    return count


def _create_s3_client():
    client_kwargs = {"region_name": REGION}
    if AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY:
        client_kwargs["aws_access_key_id"] = AWS_ACCESS_KEY_ID
        client_kwargs["aws_secret_access_key"] = AWS_SECRET_ACCESS_KEY
        if AWS_SESSION_TOKEN:
            client_kwargs["aws_session_token"] = AWS_SESSION_TOKEN
    return boto3.client("s3", **client_kwargs)


def _list_object_keys(s3_client):
    paginator = s3_client.get_paginator("list_objects_v2")
    pages = paginator.paginate(Bucket=BUCKET_NAME)

    keys = []
    for page in pages:
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if not key.endswith("/"):
                keys.append(key)
    return keys


def _download_one_object(s3_client, key):
    local_file_path = TARGET_DIR / key
    local_file_path.parent.mkdir(parents=True, exist_ok=True)
    s3_client.download_file(BUCKET_NAME, key, str(local_file_path))


def download_s3_objects(file_count=None, max_workers=12):
    """Download objects from S3 bucket to local directory with multithreading."""
    start_time = time.time()
    try:
        s3_client = _create_s3_client()
        all_keys = _list_object_keys(s3_client)

        if not all_keys:
            LOGGER.warning("No objects found in the bucket.")
            return

        if file_count is not None:
            all_keys = all_keys[:file_count]

        to_download = []
        skipped_existing = 0

        # Skip duplicates by checking if local file already exists.
        for key in all_keys:
            local_file_path = TARGET_DIR / key
            if local_file_path.exists():
                skipped_existing += 1
                continue
            to_download.append(key)

        requested_files = len(all_keys)
        total_to_download = len(to_download)

        LOGGER.info(
            "Requested=%s | Already exists (skipped)=%s | To download=%s",
            requested_files,
            skipped_existing,
            total_to_download,
        )

        if total_to_download == 0:
            LOGGER.info("All requested files already exist. Nothing to download.")
            return

        done = 0
        failed = 0
        counter_lock = threading.Lock()

        def _download_and_report(key):
            nonlocal done, failed
            try:
                _download_one_object(s3_client, key)
                ok = True
                error = None
            except Exception as exc:
                ok = False
                error = exc

            with counter_lock:
                if ok:
                    done += 1
                else:
                    failed += 1
                completed = done + failed
                left = total_to_download - completed
                progress_pct = (completed / total_to_download) * 100
                LOGGER.info(
                    "Done=%s/%s (%.2f%%) | Left=%s | Success=%s | Failed=%s | File=%s",
                    completed,
                    total_to_download,
                    progress_pct,
                    left,
                    done,
                    failed,
                    key,
                )

            if error is not None:
                raise error

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_download_and_report, key) for key in to_download]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    LOGGER.error("Error downloading a file: %s", str(e))

        duration_seconds = time.time() - start_time
        files_per_sec = done / duration_seconds if duration_seconds > 0 else 0.0

        LOGGER.info(
            "Download complete | Success=%s | Failed=%s | Skipped existing=%s | Duration=%.2fs | Throughput=%.2f files/s",
            done,
            failed,
            skipped_existing,
            duration_seconds,
            files_per_sec,
        )

    except ValueError as e:
        LOGGER.error("Invalid argument: %s", str(e))
    except Exception as e:
        LOGGER.exception("Error downloading objects: %s", str(e))
        LOGGER.error(
            "Check bucket name/region and verify your AWS credentials and permissions."
        )


def _build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Download objects from S3 bucket into Data/Laws"
    )
    parser.add_argument(
        "--files",
        default="all",
        help="How many files to download. Use a positive integer or 'all' (default: all).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=12,
        help="Number of parallel download threads (default: 12).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Log level for realtime output (default: INFO).",
    )
    return parser


if __name__ == "__main__":
    parser = _build_arg_parser()
    args = parser.parse_args()
    _configure_logging(args.log_level)

    if args.workers <= 0:
        LOGGER.error("Invalid argument: --workers must be a positive integer.")
    else:
        parsed_file_count = _parse_file_count(args.files)
        download_s3_objects(file_count=parsed_file_count, max_workers=args.workers)
