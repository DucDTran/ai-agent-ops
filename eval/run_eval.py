from __future__ import annotations

import subprocess
import sys
import time

from loguru import logger

from eval.logging_utils import configure_logger


def _run(module: str) -> None:
    cmd = [sys.executable, "-m", module]
    logger.info(f"Running {' '.join(cmd)}")
    t0 = time.time()
    subprocess.run(cmd, check=True)
    logger.info(f"Finished {module} in {time.time() - t0:.1f}s")


def main() -> None:
    configure_logger("run_eval")
    logger.info("Starting full evaluation suite")
    _run("eval.run_ml_eval")
    _run("eval.run_agent_eval")
    _run("eval.run_llm_judge")
    _run("eval.run_baseline")
    _run("eval.plot_comparison")
    logger.info("Evaluation suite complete")


if __name__ == "__main__":
    main()
