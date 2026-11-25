"""Analyze the Project 3 cup-stacking trials: the results sheet (pass/fail, failure point)
joined with each run's log folder (transfers.json, run.json, feedback_events.csv).

Runs are grouped by gripper angle (--tilt: 50-90 deg, or auto) and stack distance (near
~0.2 m, far ~0.25 m from the base). Saves PDF figures and CSV tables to
analysis/figures/project_3/.

Usage:
    uv run --with matplotlib python analysis/analyze_project_3.py
"""

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "analysis" / "project_3_results.csv"
OUT_DIR = ROOT / "analysis" / "figures" / "project_3"

TILTS = ("50 deg", "60 deg", "70 deg", "80 deg", "90 deg", "auto")
TILT_LABELS = ("50°", "60°", "70°", "80°", "90°", "Auto")
DISTANCES = ("near", "far")
DISTANCE_LABEL = {"near": "Near stack (0.20 m)", "far": "Far stack (0.25 m)"}
NEAR_FAR_SPLIT_Y = -0.23  # stack y (m): nearer the base than this is "near"
PICKUPS = [f"U{i}" for i in range(1, 7)] + [f"D{i}" for i in range(1, 7)]  # up-stack, then down-stack pickups

# Failure reasons, as categories (first match wins).
REASONS = (
    ("picked up two cups", re.compile(r"two cups|2 cups", re.I)),
    ("gripped above / missed cup", re.compile(r"above cup|missed cup", re.I)),
    ("pushed cup off pyramid", re.compile(r"pushed cup off", re.I)),
    ("cup fell off pyramid", re.compile(r"fell off of pyramid", re.I)),
    ("missed / leaned on stack", re.compile(r"stack|leaning", re.I)),
    ("cup not detected", re.compile(r"detect", re.I)),
)

# Validated categorical slots (dataviz reference palette, light mode).
DISTANCE_COLOR = {"near": "#2a78d6", "far": "#eb6834"}
REASON_COLOR = dict(zip((name for name, _ in REASONS), ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")))
# Requested 50-90 deg: categorical hues validated all-pairs (worst CVD pair red/aqua is in the 6-8
# band, so each line also has its own marker).
ANGLE_COLORS = ("#e34948", "#eda100", "#008300", "#1baf7a", "#2a78d6")
ANGLE_MARKERS = ("o", "s", "^", "D", "v")
SUCCESS_COLOR = "#d6d5d0"
TIME_COLORS = ("#52514e", "#9c9b95", "#c3c2b7", "#e4e4e0")  # moving, settling, camera looks, other
INK = "#2b2b29"
MUTED = "#6f6f6b"
GRID = "#e4e4e0"
SURFACE = "#ffffff"


@dataclass
class Pickup:
    label: str  # U1..U6, D1..D6
    requested: float | None  # the run's fixed angle; None for auto
    chosen: float  # what the planner picked
    commanded: float  # after the wrist height settle
    measured: float  # from the joint reads
    dz_mm: float  # measured - planned tip height
    radial_mm: float  # measured - planned tip, away from the base
    wrist_shift_deg: float


@dataclass
class Run:
    number: int
    tilt: str
    distance: str
    upstack: bool
    full: bool
    fail_action: str
    reason: str
    log: Path
    duration_s: float = 0.0
    pickups: list = field(default_factory=list)
    stack_drift_mm: list = field(default_factory=list)  # per up-stack pickup, from where the stack was first seen
    time_split_s: dict = field(default_factory=dict)  # moving, settling, looks, other


def reason_category(text: str) -> str:
    return next((name for name, pattern in REASONS if pattern.search(text)), "other")


def read_runs() -> list:
    runs = []
    for row in csv.DictReader(RESULTS_PATH.open()):
        run = Run(number=int(row["Run"]), tilt=row["Tilt"],
                  distance="near" if float(row["Stack y"]) > NEAR_FAR_SPLIT_Y else "far",
                  upstack=row["Upstack Pass/Fail"] == "pass", full=row["Downstack Pass/Fail"] == "pass",
                  fail_action=row["Fail Action"], reason=reason_category(row["Failure Reason"]) if row["Failure Reason"] else "",
                  log=ROOT / row["Log"])
        read_log(run)
        runs.append(run)
    return runs


def read_log(run: Run):
    summary = json.loads((run.log / "run.json").read_text())
    run.duration_s = summary.get("duration_s") or 0.0
    transfers = json.loads((run.log / "transfers.json").read_text())
    requested = None if run.tilt == "auto" else float(run.tilt.split()[0])
    counts = Counter()
    first_xy = None
    for transfer in transfers:
        phase = transfer["phase"]
        counts[phase] += 1
        label = f"{'U' if phase == 'up' else 'D'}{counts[phase]}"
        if phase == "up" and transfer.get("stack_xy"):
            xy = transfer["stack_xy"]
            first_xy = first_xy or xy
            run.stack_drift_mm.append(math.dist(xy, first_xy) * 1000)
        reached = transfer.get("pick_reached") or {}
        if "measured_tilt_deg" not in reached or transfer.get("pick_tilt_deg") is None:
            continue
        planned, measured = reached["commanded_tip"], reached["measured_tip"]
        outward = [v / math.hypot(*planned[:2]) for v in planned[:2]]
        run.pickups.append(Pickup(
            label=label, requested=requested, chosen=transfer["pick_tilt_deg"],
            commanded=reached["commanded_tilt_deg"], measured=reached["measured_tilt_deg"],
            dz_mm=(measured[2] - planned[2]) * 1000,
            radial_mm=((measured[0] - planned[0]) * outward[0] + (measured[1] - planned[1]) * outward[1]) * 1000,
            wrist_shift_deg=reached.get("wrist_shift_deg", 0.0)))
    split = Counter()
    for event in csv.DictReader((run.log / "feedback_events.csv").open()):
        if event["event"] not in ("move", "settle"):
            continue
        key = "looks" if "look" in event["line"] else ("moving" if event["event"] == "move" else "settling")
        split[key] += float(event["duration_s"])
    split["other"] = max(0.0, run.duration_s - sum(split.values()))
    run.time_split_s = dict(split)


# --- Statistics ---


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple:
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return center - half, center + half


def fisher_exact(a: int, b: int, c: int, d: int) -> float:
    """Two-sided p for the 2x2 table [[a, b], [c, d]]: tables no likelier than the observed one."""
    row1, row2, col1 = a + b, c + d, a + c

    def p(x):
        return math.comb(row1, x) * math.comb(row2, col1 - x) / math.comb(row1 + row2, col1)

    observed = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, col1 - row2), min(col1, row1) + 1) if p(x) <= observed * (1 + 1e-9)))


def write_csv(name: str, header: list, rows: list):
    with (OUT_DIR / f"{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    print(f"Saved {OUT_DIR / name}.csv")


# --- Plotting ---


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def save(fig, name: str, rect=(0, 0, 1, 1)):
    fig.tight_layout(rect=rect)
    fig.savefig(OUT_DIR / f"{name}.pdf", facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved {OUT_DIR / name}.pdf")


def distance_legend(fig, extra=(), bars=False):
    handles = [Patch(facecolor=DISTANCE_COLOR[d], label=DISTANCE_LABEL[d]) if bars else
               Line2D([], [], color=DISTANCE_COLOR[d], marker="o", linewidth=2, label=DISTANCE_LABEL[d]) for d in DISTANCES]
    fig.legend(handles=[*handles, *extra], loc="lower center", ncol=len(handles) + len(extra), frameon=False, fontsize=9)


def strips_by_pickup(ax, values: dict):
    """values[distance][pickup] -> list: each value a faint dot, the per-pickup mean a line."""
    x = {label: i for i, label in enumerate(PICKUPS)}
    for offset, distance in zip((-0.15, 0.15), DISTANCES):
        color = DISTANCE_COLOR[distance]
        means = []
        for label in PICKUPS:
            v = values[distance].get(label, [])
            ax.scatter([x[label] + offset] * len(v), v, s=16, color=color, alpha=0.3, linewidths=0, zorder=2)
            means.append(statistics.mean(v) if v else float("nan"))
        for part in (slice(0, 6), slice(6, 12)):  # up-stack and down-stack drawn apart
            ax.plot([x[p] + offset for p in PICKUPS[part]], means[part], color=color, linewidth=2, marker="o",
                    markersize=5, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3)
    ax.set_xticks(range(len(PICKUPS)), PICKUPS)
    ax.axvline(5.5, color=MUTED, linewidth=1, linestyle=":")
    ax.axhline(0, color=MUTED, linewidth=0.8)


def plot_success_rates(runs):
    """Success rate per fixed angle as a line per distance with its 95% Wilson band; auto as a
    separate point (with its interval) past a divider."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, facecolor=SURFACE)
    rows = []
    fixed = list(range(len(TILTS) - 1))
    auto_x = len(TILTS) - 1 + 0.4
    for ax, (what, passed) in zip(axes, (("Up-stack", lambda r: r.upstack), ("Full sequence", lambda r: r.full))):
        style_axes(ax)
        for offset, distance in zip((-0.06, 0.06), DISTANCES):
            color = DISTANCE_COLOR[distance]
            rates, lows, highs = [], [], []
            for tilt in TILTS:
                group = [r for r in runs if r.tilt == tilt and r.distance == distance]
                k, n = sum(passed(r) for r in group), len(group)
                lo, hi = wilson_interval(k, n)
                rates.append(100 * k / n)
                lows.append(100 * lo)
                highs.append(100 * hi)
                rows.append([what, tilt, distance, k, n, f"{100 * k / n:.0f}", f"{100 * lo:.0f}-{100 * hi:.0f}"])
            ax.fill_between(fixed, lows[:-1], highs[:-1], color=color, alpha=0.12, linewidth=0)
            ax.plot(fixed, rates[:-1], color=color, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE,
                    markeredgewidth=1)
            ax.errorbar([auto_x + offset], [rates[-1]], yerr=[[rates[-1] - lows[-1]], [highs[-1] - rates[-1]]], color=color,
                        marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1, elinewidth=1.5, capsize=3,
                        alpha=0.9)
        ax.axvline((fixed[-1] + auto_x) / 2, color=MUTED, linewidth=1, linestyle=":")
        ax.set_xticks([*fixed, auto_x], TILT_LABELS)
        ax.set_xlabel("Gripper angle")
        ax.set_title(what, loc="left", fontsize=10)
        ax.set_ylim(-5, 105)
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Success Rate by Gripper Angle and Stack Distance", x=0.01, ha="left", fontsize=11)
    distance_legend(fig)
    save(fig, "success_rates", rect=(0, 0.06, 1, 1))
    write_csv("success_rates", ["sequence", "tilt", "distance", "successes", "trials", "rate_pct", "ci95_pct"], rows)


def pooled_comparisons(runs):
    """Fisher's exact tests on pooled groups, which have more trials than any single configuration."""
    fixed = [r for r in runs if r.tilt != "auto"]
    comparisons = [
        ("near vs far (all angles)", [r for r in runs if r.distance == "near"], [r for r in runs if r.distance == "far"]),
        ("auto vs fixed angles", [r for r in runs if r.tilt == "auto"], fixed),
    ]
    for i, a in enumerate(TILTS):
        for b in TILTS[i + 1:]:
            comparisons.append((f"{a} vs {b} (both distances)", [r for r in runs if r.tilt == a], [r for r in runs if r.tilt == b]))
    rows = []
    for name, group_a, group_b in comparisons:
        for what, passed in (("up-stack", lambda r: r.upstack), ("full", lambda r: r.full)):
            ka, kb = sum(map(passed, group_a)), sum(map(passed, group_b))
            p = fisher_exact(ka, len(group_a) - ka, kb, len(group_b) - kb)
            rows.append([name, what, f"{ka}/{len(group_a)}", f"{kb}/{len(group_b)}", f"{p:.3f}", "*" if p < 0.05 else ""])
    write_csv("pooled_comparisons", ["comparison", "sequence", "group a", "group b", "fisher_p", "p<0.05"], rows)
    for row in rows:
        if row[-1]:
            print("  significant:", row)


def plot_outcomes(runs):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True, facecolor=SURFACE)
    categories = [name for name, _ in REASONS]
    rows = []
    for ax, distance in zip(axes, DISTANCES):
        style_axes(ax)
        for i, tilt in enumerate(TILTS):
            group = [r for r in runs if r.tilt == tilt and r.distance == distance]
            bottom = sum(r.full for r in group)
            ax.bar(i, bottom, width=0.7, color=SUCCESS_COLOR, edgecolor=SURFACE, linewidth=1)
            for phase, hatch in (("up", None), ("down", "///")):
                for category in categories:
                    count = sum(1 for r in group if not r.full and r.reason == category and (r.upstack == (phase == "down")))
                    if count:
                        ax.bar(i, count, bottom=bottom, width=0.7, color=REASON_COLOR[category], hatch=hatch,
                               edgecolor=SURFACE, linewidth=1)
                        bottom += count
                    rows.append([tilt, distance, phase, category, count])
        ax.set_xticks(range(len(TILTS)), TILT_LABELS)
        ax.set_xlabel("gripper angle (90° = horizontal)")
        ax.set_title(DISTANCE_LABEL[distance], loc="left", fontsize=10)
    axes[0].set_ylabel("trials")
    handles = [Patch(facecolor=SUCCESS_COLOR, label="full success")]
    handles += [Patch(facecolor=REASON_COLOR[c], label=c) for c in categories]
    handles.append(Patch(facecolor=SURFACE, edgecolor=MUTED, hatch="///", label="hatched: failed down-stacking"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    fig.suptitle("Trial outcomes: where and why runs failed", x=0.01, ha="left", fontsize=11)
    save(fig, "outcomes", rect=(0, 0.14, 1, 1))
    write_csv("outcomes", ["tilt", "distance", "phase", "reason", "trials"], rows)


def plot_angle_error(runs, wide=False):
    """Mean deviation of the executed gripper angle (from the measured joints) from the requested
    one at each pickup, one line per requested angle; near and far in separate panels (stacked,
    or side by side if `wide`, for slides)."""
    tilts = TILTS[:-1]
    if wide:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, facecolor=SURFACE)
    else:
        fig, axes = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, sharey=True, facecolor=SURFACE)
    x = {label: i for i, label in enumerate(PICKUPS)}
    rows = []
    for ax, distance in zip(axes, DISTANCES):
        style_axes(ax)
        for tilt, color, marker in zip(tilts, ANGLE_COLORS, ANGLE_MARKERS):
            by_pickup = defaultdict(list)
            for run in runs:
                if run.tilt == tilt and run.distance == distance:
                    for p in run.pickups:
                        by_pickup[p.label].append(p.measured - p.requested)
            means = [statistics.mean(by_pickup[label]) if by_pickup[label] else float("nan") for label in PICKUPS]
            for part in (slice(0, 6), slice(6, 12)):  # up-stack and down-stack drawn apart
                ax.plot([x[label] for label in PICKUPS[part]], means[part], color=color, linewidth=2, marker=marker,
                        markersize=6, markeredgecolor=SURFACE, markeredgewidth=1)
            rows += [[distance, tilt, label, len(by_pickup[label]), f"{statistics.mean(by_pickup[label]):+.1f}"]
                     for label in PICKUPS if by_pickup[label]]
        ax.axvline(5.5, color=MUTED, linewidth=1, linestyle=":")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(DISTANCE_LABEL[distance], loc="left", fontsize=10)
        ax.set_ylabel("Deviation (°)")
    axes[0].annotate("Down-stack →", (5.5, 0), xytext=(4, 4), textcoords="offset points", xycoords=("data", "axes fraction"),
                     color=MUTED, fontsize=8, va="bottom")
    for ax in (axes if wide else axes[-1:]):
        ax.set_xticks(range(len(PICKUPS)), PICKUPS)
        ax.set_xlabel("Pickup (U: up-stack, D: down-stack)")
    fig.suptitle("Mean Gripper Angle Deviation at Each Pickup", x=0.01, ha="left", fontsize=11)
    fig.legend(handles=[Line2D([], [], color=c, marker=m, markersize=6, markeredgecolor=SURFACE, linewidth=2,
                               label=f"Requested {t.replace(' deg', '°')}")
                        for t, c, m in zip(tilts, ANGLE_COLORS, ANGLE_MARKERS)], loc="lower center", ncol=len(tilts),
               frameon=False, fontsize=9)
    save(fig, "angle_error_by_pickup_wide" if wide else "angle_error_by_pickup", rect=(0, 0.07 if wide else 0.05, 1, 1))
    if not wide:
        write_csv("angle_error_by_pickup", ["distance", "requested", "pickup", "n", "mean_deviation_deg"], rows)


def plot_off_angle(runs):
    """How often the planner couldn't use the requested angle, per fixed angle; near and far in
    separate panels."""
    tilts = TILTS[:-1]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, facecolor=SURFACE)
    rows = []
    for ax, distance in zip(axes, DISTANCES):
        style_axes(ax)
        rates = []
        for tilt in tilts:
            pickups = [p for r in runs if r.tilt == tilt and r.distance == distance for p in r.pickups]
            off = sum(abs(p.chosen - p.requested) > 1e-6 for p in pickups)
            rates.append(100 * off / len(pickups) if pickups else 0.0)
            rows.append([tilt, distance, off, len(pickups)])
            ax.annotate(f"{off}/{len(pickups)}", (len(rates) - 1, rates[-1]), xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8, color=MUTED)
        ax.bar(range(len(tilts)), rates, width=0.6, color=DISTANCE_COLOR[distance], edgecolor=SURFACE, linewidth=1)
        ax.set_xticks(range(len(tilts)), TILT_LABELS[:-1])
        ax.set_xlabel("Requested gripper angle")
        ax.set_title(DISTANCE_LABEL[distance], loc="left", fontsize=10)
        ax.set_ylim(0, 108)
    axes[0].set_ylabel("Pickups at a fallback angle (%)")
    fig.suptitle("Pickups Executed at a Fallback Gripper Angle", x=0.01, ha="left", fontsize=11)
    save(fig, "off_angle_rate")
    write_csv("off_angle_rate", ["tilt", "distance", "pickups_off_angle", "pickups"], rows)


def plot_tip_error(runs):
    parts = (("Height (measured − planned)", lambda p: p.dz_mm), ("Reach (measured − planned, + away from the base)", lambda p: p.radial_mm))
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True, facecolor=SURFACE)
    rows = []
    for ax, (title, value) in zip(axes, parts):
        style_axes(ax)
        values = {d: defaultdict(list) for d in DISTANCES}
        for run in runs:
            for p in run.pickups:
                values[run.distance][p.label].append(value(p))
        strips_by_pickup(ax, values)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("mm")
        for d in DISTANCES:
            for label in PICKUPS:
                v = values[d].get(label, [])
                if v:
                    rows.append([title, d, label, len(v), f"{statistics.mean(v):+.1f}", f"{statistics.pstdev(v):.1f}"])
    axes[-1].set_xlabel("pickup (U: up-stack, D: down-stack, in order)")
    fig.suptitle("Fingertip position at each pickup, by the measured joints", x=0.01, ha="left", fontsize=11)
    distance_legend(fig)
    save(fig, "tip_error_by_pickup", rect=(0, 0.05, 1, 1))
    write_csv("tip_error_by_pickup", ["component", "distance", "pickup", "n", "mean_mm", "sd_mm"], rows)


def plot_stack_drift(runs):
    fig, ax = plt.subplots(figsize=(7, 3.6), facecolor=SURFACE)
    style_axes(ax)
    rows = []
    for distance in DISTANCES:
        by_pickup = defaultdict(list)
        for run in runs:
            if run.distance == distance:
                for i, drift in enumerate(run.stack_drift_mm, start=1):
                    by_pickup[i].append(drift)
                ax.plot(range(1, len(run.stack_drift_mm) + 1), run.stack_drift_mm, color=DISTANCE_COLOR[distance], alpha=0.15,
                        linewidth=1)
        xs = sorted(by_pickup)
        ax.plot(xs, [statistics.mean(by_pickup[x]) for x in xs], color=DISTANCE_COLOR[distance], linewidth=2.5, marker="o",
                markersize=6, markeredgecolor=SURFACE, markeredgewidth=1)
        rows += [[distance, x, len(by_pickup[x]), f"{statistics.mean(by_pickup[x]):.1f}", f"{max(by_pickup[x]):.1f}"] for x in xs]
    ax.set_xticks(range(1, 7), [f"U{i}" for i in range(1, 7)])
    ax.set_xlabel("Up-stack pickup")
    ax.set_ylabel("Stack displacement (mm)")
    ax.set_title("Initial Stack Displacement During Up-Stacking", loc="left", fontsize=11)
    distance_legend(fig)
    save(fig, "stack_drift", rect=(0, 0.08, 1, 1))
    write_csv("stack_drift", ["distance", "pickup", "runs", "mean_mm", "max_mm"], rows)


def plot_run_time(runs):
    """Full-sequence runs only, so durations compare like with like."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, facecolor=SURFACE)
    keys = ("moving", "settling", "looks", "other")
    labels = ("moving", "settling", "camera looks", "planning, vision and other")
    rows = []
    for ax, distance in zip(axes, DISTANCES):
        style_axes(ax)
        for i, tilt in enumerate(TILTS):
            group = [r for r in runs if r.tilt == tilt and r.distance == distance and r.full]
            if not group:
                continue
            bottom = 0.0
            for key, color in zip(keys, TIME_COLORS):
                height = statistics.mean(r.time_split_s.get(key, 0.0) for r in group) / 60
                ax.bar(i, height, bottom=bottom, width=0.7, color=color, edgecolor=SURFACE, linewidth=1)
                bottom += height
            ax.annotate(f"n={len(group)}", (i, bottom), xytext=(0, 3), textcoords="offset points", ha="center",
                        fontsize=8, color=MUTED)
            rows.append([tilt, distance, len(group), f"{statistics.mean(r.duration_s for r in group):.0f}",
                         *(f"{statistics.mean(r.time_split_s.get(k, 0.0) for r in group):.0f}" for k in keys)])
        ax.set_xticks(range(len(TILTS)), TILT_LABELS)
        ax.set_xlabel("gripper angle (90° = horizontal)")
        ax.set_title(DISTANCE_LABEL[distance], loc="left", fontsize=10)
    axes[0].set_ylabel("mean run time (min)")
    fig.legend(handles=[Patch(facecolor=c, label=l) for c, l in zip(TIME_COLORS, labels)], loc="lower center", ncol=4,
               frameon=False, fontsize=9)
    fig.suptitle("Full-sequence run time and where it goes (successful runs only)", x=0.01, ha="left", fontsize=11)
    save(fig, "run_time", rect=(0, 0.07, 1, 1))
    write_csv("run_time", ["tilt", "distance", "runs", "mean_s", *(f"{k}_s" for k in keys)], rows)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = read_runs()
    print(f"{len(runs)} runs, {sum(len(r.pickups) for r in runs)} pickups")
    unknown = [r.number for r in runs if r.reason == "other"]
    if unknown:
        print(f"  runs with an uncategorized failure reason: {unknown}")
    plot_success_rates(runs)
    pooled_comparisons(runs)
    plot_outcomes(runs)
    plot_angle_error(runs)
    plot_angle_error(runs, wide=True)
    plot_off_angle(runs)
    plot_tip_error(runs)
    plot_stack_drift(runs)
    plot_run_time(runs)


if __name__ == "__main__":
    main()
