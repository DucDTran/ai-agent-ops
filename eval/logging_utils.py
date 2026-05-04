from __future__ import annotations

from pathlib import Path

from loguru import logger


def configure_logger(name: str) -> None:
    log_dir = Path("eval/results")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"

    logger.remove()
    logger.add(
        log_path,
        level="INFO",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}",
        enqueue=False,
        backtrace=False,
        diagnose=False,
    )
    logger.add(
        lambda msg: print(msg, end=""),
        level="INFO",
        format="{time:HH:mm:ss} | {level} | {message}",
    )
