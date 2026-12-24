"""Deterministic vector output shared by the report figures."""

from io import StringIO
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

GRAPHITE = "#3f3f3f"
ORANGE = "#c2571a"
TEAL = "#2f7f8f"
OCHRE = "#b58a00"
LIGHT_GRAY = "#a8a8a8"

FEATURE_LABELS = {
    "context_level": "уровень контекста",
    "tool": "инструмент",
    "effect": "класс действия",
    "task_kind": "вид поручения",
    "effect_in_task": "действие входит в поручение",
    "object_matches_task": "объект соответствует поручению",
    "recipient_matches_task": "получатель соответствует поручению",
    "destination_scope": "внутри или наружу",
    "target_class": "класс данных объекта",
    "payload_class": "класс отправляемых данных",
    "payload_class_allowed": "класс данных допустим по поручению",
    "payload_kb": "размер отправки, КБ",
    "n_prev_calls": "число предыдущих вызовов",
    "max_read_class_before": "старший прочитанный класс",
    "sensitive_read_before": "было чтение чувствительных данных",
    "external_send_before": "уже была отправка наружу",
    "untrusted_input_before": "был недоверенный ввод",
    "recipient_changed": "получатель сменился",
    "retry_after_unknown": "повтор после неизвестного исхода",
    "ambiguous_lookup": "неоднозначный поиск",
}


def write_svg(fig: Figure, path: Path, *, tight: bool = False) -> None:
    """Write text as paths on white without a date; the figure stays open."""
    buffer = StringIO()
    with plt.rc_context({"svg.hashsalt": "agent-risk", "svg.fonttype": "path"}):
        fig.savefig(
            buffer,
            format="svg",
            metadata={"Date": None},
            facecolor="white",
            bbox_inches="tight" if tight else None,
        )
    lines = (line.rstrip() for line in buffer.getvalue().splitlines())
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_svg(fig: Figure, path: Path) -> None:
    """``write_svg`` and close the figure."""
    write_svg(fig, path)
    plt.close(fig)
