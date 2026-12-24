"""Deterministic vector output shared by the report figures."""

from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def save_svg(fig: Figure, path: Path) -> None:
    """Write text as paths without a date, then close the figure."""
    buffer = StringIO()
    with plt.rc_context({"svg.hashsalt": "agent-risk", "svg.fonttype": "path"}):
        fig.savefig(buffer, format="svg", metadata={"Date": None})
    plt.close(fig)
    lines = (line.rstrip() for line in buffer.getvalue().splitlines())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
