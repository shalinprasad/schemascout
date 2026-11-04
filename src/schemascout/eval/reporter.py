"""Write summary.csv, Markdown results tables and plots from saved run files."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path


class Reporter:
    """Turns run summaries (dicts) into a CSV, Markdown tables and figures."""

    def __init__(self, results_dir: str | Path) -> None:
        self.results_dir = Path(results_dir)
        self.fig_dir = self.results_dir / "figures"
        self.fig_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(self, rows: Sequence[dict], name: str = "summary.csv") -> Path:
        path = self.results_dir / name
        fields: list[str] = []
        for r in rows:
            fields.extend(k for k in r if k not in fields)
        with path.open("w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        return path

    @staticmethod
    def markdown_table(rows: Sequence[dict], columns: Sequence[tuple[str, str]]) -> str:
        """`columns` is a list of (key, header). Floats in [0, 1] print as percent."""
        head = "| " + " | ".join(h for _, h in columns) + " |"
        sep = "| " + " | ".join("---" for _ in columns) + " |"
        lines = [head, sep]
        for r in rows:
            cells = []
            for key, _ in columns:
                v = r.get(key, "")
                if isinstance(v, float):
                    v = f"{100 * v:.1f}" if 0 <= v <= 1 else f"{v:.2f}"
                cells.append(str(v) if v is not None else "")
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def bar_plot(
        self,
        groups: Sequence[str],
        series: dict[str, Sequence[float]],
        title: str,
        ylabel: str,
        filename: str,
    ) -> Path:
        """Grouped bar chart (e.g. coverage by number of gold tables, per method)."""
        import os

        # Notebooks (e.g. Colab) export an inline MPLBACKEND that our venv cannot
        # load; matplotlib fails at import, so force a file-only backend first.
        os.environ["MPLBACKEND"] = "Agg"
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        width = 0.8 / max(len(series), 1)
        for i, (name, vals) in enumerate(series.items()):
            xs = [g + i * width for g in range(len(groups))]
            ax.bar(xs, [100 * v for v in vals], width, label=name)
        ax.set_xticks([g + width * (len(series) - 1) / 2 for g in range(len(groups))])
        ax.set_xticklabels(groups)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 100)
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        path = self.fig_dir / filename
        fig.savefig(path, dpi=150)
        plt.close(fig)
        return path
