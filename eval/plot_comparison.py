from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
from loguru import logger

from eval.logging_utils import configure_logger


def main() -> None:
    configure_logger("plot_comparison")
    results_dir = Path("eval/results")
    llm = json.loads((results_dir / "llm_judge.json").read_text(encoding="utf-8"))
    base = json.loads((results_dir / "baseline_judge.json").read_text(encoding="utf-8"))

    axes = ["relevance", "grounding", "policy_compliance", "reasoning_quality"]
    agent_vals = [llm["aggregate"].get(f"mean_{a}", 0.0) for a in axes]
    base_vals = [base["aggregate"].get(f"mean_{a}", 0.0) for a in axes]

    x = range(len(axes))
    width = 0.36

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], agent_vals, width=width, label="Agent")
    plt.bar([i + width / 2 for i in x], base_vals, width=width, label="Baseline")
    plt.xticks(list(x), axes, rotation=20)
    plt.ylim(0, 5)
    plt.ylabel("Mean judge score")
    plt.title("Agent vs Baseline (LLM Judge)")
    plt.legend()
    plt.tight_layout()
    out = results_dir / "agent_vs_baseline.png"
    plt.savefig(out)
    plt.close()
    logger.info(f"Saved {out}")


if __name__ == "__main__":
    main()
