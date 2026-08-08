"""Chart rendering — converts ChartData from RAGResponse into matplotlib figures."""

import logging
from pathlib import Path

import matplotlib.pyplot as plt

from .models import ChartData

logger = logging.getLogger(__name__)

RESULTS_DIR = Path("results")


def render_chart(chart_data: ChartData, filename: str | None = None) -> Path:
    """Render a bar, pie, or line chart from structured ChartData.

    Args:
        chart_data: Structured numeric data from RAGResponse.
        filename: Output filename stem (without extension). Auto-generated if None.

    Returns:
        Path to the saved PNG file.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    match chart_data.chart_type:
        case "pie":
            ax.pie(chart_data.values, labels=chart_data.labels, autopct="%1.1f%%")
        case "line":
            ax.plot(chart_data.labels, chart_data.values, marker="o")
            ax.set_xlabel("Period")
            ylabel = chart_data.unit or "Value"
            ax.set_ylabel(ylabel)
            ax.grid(True, alpha=0.3)
        case _:  # bar (default)
            bars = ax.bar(chart_data.labels, chart_data.values)
            ylabel = chart_data.unit or "Value"
            ax.set_ylabel(ylabel)
            ax.bar_label(bars, fmt="%.1f")

    ax.set_title(chart_data.title)
    plt.tight_layout()

    stem = filename or chart_data.title.lower().replace(" ", "_")[:50]
    out_path = RESULTS_DIR / f"{stem}.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    logger.info("Chart saved: %s", out_path)
    return out_path
