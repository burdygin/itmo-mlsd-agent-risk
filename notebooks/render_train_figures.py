"""Draw the v0 EDA figures from train families only, with the notebook's own plotting cells.

Running 01_eda_synthetic.ipynb as a whole also reads test and challenge rows. This script
executes its code cells against tables from which every non-train row is dropped before
parsing; only the ``split`` column of ``scenarios`` is looked at to choose the families.

    uv run --frozen python notebooks/render_train_figures.py
"""

import ast
import csv
import gzip
import io
import json
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import pandas as pd

from agent_risk import tables

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "01_eda_synthetic.ipynb"
DATA = ROOT / "data" / "synthetic" / "v0"
# setup, tables, volume, typed rows, train frame, balance, contrast, single-feature AUC,
# rules, payload
CELLS = (1, 3, 4, 7, 9, 12, 15, 18, 22, 29)


def train_families() -> set[str]:
    with gzip.open(DATA / "scenarios.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        return {r["family_id"] for r in csv.DictReader(stream) if r["split"] == "train"}


def train_only(path: Path, families: set[str]) -> str:
    """Header and train rows of a table keyed by ``call_id`` or ``family_id`` first."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        header = stream.readline()
        kept = [line for line in stream if line.split(",", 1)[0].split("-")[0] in families]
    return header + "".join(kept)


def main() -> None:
    families = train_families()
    read_csv, read_rows = pd.read_csv, tables.read_rows

    def filtered_csv(path: Path, **kwargs: Any) -> pd.DataFrame:
        return read_csv(io.StringIO(train_only(Path(path), families)), **kwargs)

    def filtered_rows(path: Path) -> list[dict[str, str]]:
        with tempfile.TemporaryDirectory() as folder:
            copy = Path(folder) / "train.csv.gz"
            with gzip.open(copy, "wt", encoding="utf-8", newline="") as stream:
                stream.write(train_only(path, families))
            return read_rows(copy)

    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    namespace: dict[str, Any] = {}
    pd.read_csv = filtered_csv
    try:
        for index in CELLS:
            tree = ast.parse("".join(cells[index]["source"]))
            last = tree.body.pop() if isinstance(tree.body[-1], ast.Expr) else None
            exec(compile(tree, f"cell {index}", "exec"), namespace)
            if index == 1:
                namespace["read_rows"] = filtered_rows
            if isinstance(last, ast.Expr):
                expression = compile(ast.Expression(last.value), f"cell {index}", "eval")
                value = eval(expression, namespace)
                if value is not None:
                    print(f"--- cell {index}\n{value}")
    finally:
        pd.read_csv = read_csv


if __name__ == "__main__":
    main()
