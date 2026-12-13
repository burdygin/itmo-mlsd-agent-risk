"""Build the HW4 figures from the downloaded load summaries."""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.ticker import ScalarFormatter

from agent_risk.dataset import json_mapping, read_json
from agent_risk.serving.benchmark import TIMELINE
from agent_risk.serving.contracts import Route
from agent_risk.serving.load_client import SECONDS

COLORS = ("#006c9e", "#c2571a", "#5b4b91")
MARKERS = ("o", "s", "^")


def _number(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError(f"expected a number: {value!r}")
    return float(value)


def _points(value: object) -> list[dict[str, object]]:
    if not isinstance(value, list):
        raise ValueError("expected a list of load points")
    return [json_mapping(row) for row in value]


def _x_axis(ax: Axes, frequencies: list[float]) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(frequencies)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.tick_params(axis="x", labelrotation=30)
    ax.set_xlabel("Заданная частота, запросов в секунду")
    ax.grid(True, which="major", alpha=0.24)


def _capacity(data: Path, out: Path) -> None:
    runs = {int(k): _points(v) for k, v in json_mapping(read_json(data / "capacity.json")).items()}
    br06 = json_mapping(read_json(data / "br06.json"))
    runs[1].insert(0, br06)
    frequencies = sorted({_number(point["offered_rps"]) for seq in runs.values() for point in seq})
    latency, panels = plt.subplots(1, 3, figsize=(11.8, 3.6), sharey=True, layout="constrained")
    throughput, target = plt.subplots(figsize=(7.3, 4.6), layout="constrained")
    axes = list(panels)
    for (workers, points), color, marker in zip(
        sorted(runs.items()), COLORS, MARKERS, strict=False
    ):
        rates = [_number(p["offered_rps"]) for p in points]
        for ax, name in zip(axes, ("p50", "p95", "p99"), strict=True):
            values = [
                _number(json_mapping(p["client_ms"])[name])
                if p["client_ms"] is not None
                else math.nan
                for p in points
            ]
            ax.plot(rates, values, color=color, marker=marker, label=f"Воркеров: {workers}")
            limited = [
                (x, y)
                for x, y, p in zip(rates, values, points, strict=True)
                if p["generator_limited"]
            ]
            if limited:
                lx, ly = zip(*limited, strict=True)
                ax.scatter(lx, ly, color="#1d1e23", marker="x", zorder=4)
        completed = [_number(p["achieved_rps"]) for p in points]
        target.plot(rates, completed, color=color, marker=marker, label=f"Воркеров: {workers}")
        limited = [
            (x, y)
            for x, y, p in zip(rates, completed, points, strict=True)
            if p["generator_limited"]
        ]
        if limited:
            lx, ly = zip(*limited, strict=True)
            target.scatter(lx, ly, color="#1d1e23", marker="x", zorder=4)
    for ax, name in zip(axes, ("p50", "p95", "p99"), strict=True):
        _x_axis(ax, frequencies)
        ax.set_title(name)
        ax.set_yscale("log")
        ax.axhline(50, color="#5d6471", linestyle="--", label="Бюджет 50 мс")
    axes[0].set_ylabel("Задержка от планового прихода, мс")
    axes[-1].legend(frameon=False, loc="upper left", fontsize=8)
    latency.savefig(out / "load_latency.png", dpi=160)
    plt.close(latency)

    _x_axis(target, frequencies)
    target.plot(
        frequencies, frequencies, color="#5d6471", linestyle="--", label="Равно заданной частоте"
    )
    target.set_yscale("symlog", base=2, linthresh=10)
    target.set_yticks([0, *frequencies])
    target.yaxis.set_major_formatter(ScalarFormatter())
    target.set_ylabel("Успешных ответов за секунду")
    target.legend(frameon=False, loc="upper left")
    throughput.savefig(out / "load_throughput.png", dpi=160)
    plt.close(throughput)


def _outage(data: Path, out: Path) -> None:
    result = json_mapping(read_json(data / "outage.json"))
    timeline = TIMELINE.validate_python(result["timeline"])
    outage = json_mapping(result["outage"])
    seconds = math.ceil(_number(result["duration_s"]))
    counters = {route: [0] * seconds for route in (Route.ALLOW, Route.CONFIRM, Route.HOLD, None)}
    for row in timeline:
        counters[row.route if row.route in counters else None][int(row.planned_s)] += 1
    fig, ax = plt.subplots(figsize=(9.0, 4.0), layout="constrained")
    if outage["stopped"] is not None and outage["ready"] is not None:
        ax.axvspan(
            _number(outage["stopped"]),
            _number(outage["ready"]),
            color="#e5e5e9",
            label="Сидкар недоступен",
        )
    for route, color in zip(
        (Route.ALLOW, Route.CONFIRM, Route.HOLD, None), (*COLORS, "#666666"), strict=True
    ):
        if route is not None or any(counters[None]):
            ax.stairs(
                counters[route],
                range(seconds + 1),
                color=color,
                label=route or "Без маршрута",
                linewidth=1.5,
            )
    first = outage["first_normal_completion_s"]
    if first is not None:
        ax.axvline(
            _number(first),
            color="#313440",
            linestyle="--",
            label="Первый штатный ответ после запуска",
        )
    ax.set(
        xlabel="Секунда запланированного прихода",
        ylabel="Запросов за секунду",
        xlim=(0, seconds),
        ylim=(0, 11),
    )
    ax.grid(axis="y", alpha=0.24)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    fig.savefig(out / "load_outage.png", dpi=160)
    plt.close(fig)


def _overload(data: Path, out: Path) -> None:
    fig, panels = plt.subplots(
        2, 1, figsize=(9.5, 6.0), sharex=True, sharey=True, layout="constrained"
    )
    for ax, name in zip(panels, ("unlimited", "limited"), strict=True):
        point = json_mapping(read_json(data / f"overload_{name}.json"))
        phases = json_mapping(point["phases"])
        before, burst, after = (
            SECONDS.validate_python(json_mapping(phases[key])["seconds"])
            for key in ("before", "burst", "after")
        )
        buckets = [*before, *burst, *after]
        ax.axvspan(len(before), len(before) + len(burst), color="#e8e9ec", label="Перегрузка")
        for key, color, label in zip(
            ("successful", "hold", "without_route"),
            COLORS,
            ("Штатный маршрут", "hold и типизированные отказы", "Без маршрута"),
            strict=True,
        ):
            ax.stairs(
                [getattr(b, key) for b in buckets],
                range(len(buckets) + 1),
                color=color,
                label=label,
                linewidth=1.4,
            )
        ax.set_title(
            "Без лимита"
            if name == "unlimited"
            else f"Лимит {point['max_concurrent_requests']} на воркер"
        )
        ax.set_yscale("symlog", base=2, linthresh=10)
        ax.set_yticks([0, 5, 10, 25, 50, 100, 200, 400, 800])
        ax.yaxis.set_major_formatter(ScalarFormatter())
        ax.set_ylabel("Запросов за секунду")
        ax.set_xlim(0, len(buckets))
        ax.grid(axis="y", alpha=0.25)
    panels[-1].set_xlabel("Секунда запланированного прихода")
    panels[-1].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.27))
    fig.savefig(out / "load_overload.png", dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("reports/metrics/load"))
    parser.add_argument("--out", type=Path, default=Path("reports/figures"))
    parser.add_argument("--overload-only", action="store_true")
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.overload_only:
        _overload(args.data, out)
        return
    _capacity(args.data, out)
    _outage(args.data, out)


if __name__ == "__main__":
    main()
