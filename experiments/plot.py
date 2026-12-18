#!/usr/bin/env python3
"""Render four experiment figures from the archived single-GPU measurements."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np

INK = "#152B43"
MUTED = "#56677B"
BLUE = "#2867AC"
ORANGE = "#CB6C21"
TEAL = "#14816F"
GRAY = "#97A9BB"
LIGHT = "#EDF2F7"
RED = "#A03D46"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.spines.bottom": False,
    "axes.titleweight": "bold", "axes.titlesize": 13,
    "pdf.fonttype": 42, "svg.fonttype": "none",
})


def read(path):
    return json.loads(path.read_text())


def canvas(number, title, subtitle):
    fig = plt.figure(figsize=(14, 9), facecolor="white")
    fig.text(.055, .958, f"EXPERIMENT {number:02d}  /  SINGLE-H100 PILOT", size=10, weight="bold", color=BLUE)
    fig.text(.055, .908, title, size=24, weight="bold")
    fig.text(.055, .867, subtitle, size=11, color=MUTED)
    fig.text(.055, .028, "1 × H100 PCIe 80 GB   •   Qwen2.5-7B-Instruct   •   vLLM 0.11.2   •   Saved pilot measurements",
             size=9, color=MUTED)
    return fig


def flow(fig, cards, y=.705, height=.12):
    ax = fig.add_axes([.055, y, .89, height])
    ax.set_axis_off()
    width = .30
    for i, (title, body) in enumerate(cards):
        left = i * .35
        ax.add_patch(FancyBboxPatch((left, .06), width, .88, boxstyle="round,pad=0.005,rounding_size=0.035",
                                   facecolor=LIGHT, edgecolor="none"))
        ax.text(left + .016, .75, title, fontsize=12, weight="bold", va="center")
        ax.text(left + .016, .43, body, fontsize=10, color=MUTED, va="center", linespacing=1.5)
        if i < 2:
            ax.annotate("", xy=(left + .341, .5), xytext=(left + .309, .5),
                        arrowprops={"arrowstyle": "->", "color": GRAY, "lw": 1.8})


def style(ax, direction="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=direction, color="#DCE4ED", linewidth=.8)
    ax.tick_params(length=0, pad=8)


def note(fig, text, y=.112):
    fig.text(.055, y, text, size=10, color=MUTED, va="top", linespacing=1.6)


def row_label(candidate):
    engine = candidate["engine"]
    return f"{'ON' if engine['prefix_caching'] else 'OFF'}   |   {'BF16' if engine['kv_cache_dtype'] == 'auto' else 'FP8'}   |   {engine['max_num_batched_tokens']:,}"


def configuration_figure(selection):
    fig = canvas(1, "Which vLLM configuration should we use?",
                 "8 configurations × 3 profiles = 24 calibration runs. Synthetic traffic; model weights stay BF16.")
    flow(fig, [
        ("Vary three launch settings", "Prefix cache: off / on\nKV cache: BF16 / FP8; batch: 2,048 / 8,192"),
        ("Replay three profiles", "IDE only / agent only / mixed\n15 s arrivals each; fixed agent cap = 4"),
        ("Select before controller trials", "Compare latency, progress and smoke score\nSame model, seed and warm-up procedure"),
    ])
    candidates = selection["calibration"]
    selected = selection["selected"]["name"]
    labels = [row_label(c) + ("  ★" if c["name"] == selected else "") for c in candidates]
    colors = [TEAL if c["name"] == selected else BLUE if c["engine"]["prefix_caching"] else GRAY for c in candidates]
    axes = [fig.add_axes([.265, .245, .29, .385]), fig.add_axes([.635, .245, .30, .385])]
    y = np.arange(len(candidates))
    for ax, metric, title, limit in zip(axes, ("ide_p95_ms", "agent_steps_per_min_per_session"),
                                      ("IDE end-to-end p95 · lower is better", "Agent steps/session/min · higher is better"), (590, 25)):
        values = [c["profiles"]["mixed"][metric] for c in candidates]
        ax.barh(y, values, height=.64, color=colors)
        ax.set_ylim(len(y) - .45, -.55)
        ax.set_xlim(0, limit)
        ax.set_yticks(y, labels if ax is axes[0] else [""] * len(y))
        ax.set_title(title, fontsize=11, loc="left", pad=15)
        ax.set_xlabel("Milliseconds" if metric == "ide_p95_ms" else "Completed steps / active session / minute", fontsize=10)
        for i, value in enumerate(values):
            ax.text(value + limit * .015, i, f"{value:.1f}", va="center", size=10, weight="bold")
        style(ax, "x")
    fig.text(.055, .65, "PREFIX  |  KV CACHE  |  BATCH TOKENS", fontsize=9, weight="bold", color=MUTED)
    fig.text(.055, .155, "SELECTED   Prefix cache ON  •  BF16 KV  •  2,048 batch tokens", fontsize=13, weight="bold", color=TEAL)
    note(fig, "Bars show the mixed profile: IDE 4 req/s, 512 → 16 tokens; 8 agent sessions, 2,048 → 128 tokens.\n"
              "No failed requests. Short calibration runs; differences are descriptive, without uncertainty estimates.", y=.10)
    return fig


def controller_figure(root):
    order = ["repeat-00-fixed", "repeat-00-threshold", "repeat-01-threshold", "repeat-01-fixed"]
    runs = [read(root / "experiment_2" / "results" / "runs" / name / "summary.json") for name in order]
    settings = read(root / "experiment_2" / "results" / "runs" / order[0] / "manifest.json")["settings"]
    fixed = np.mean([r["agent_steps_per_min_per_session"] for r in runs if r["policy"] == "fixed"])
    threshold = np.mean([r["agent_steps_per_min_per_session"] for r in runs if r["policy"] == "threshold"])
    gain = (threshold / fixed - 1) * 100
    fig = canvas(2, "Does simple admission control help agents?",
                 f"Four 80 s synthetic trials: fixed → threshold → threshold → fixed. Mean agent progress: +{gain:.1f}%.")
    band = fig.add_axes([.055, .71, .89, .115])
    band.set_axis_off()
    phases = [("0–20 s · STEADY", "IDE 4 req/s  |  agent input 1,024"),
              ("20–40 s · IDE BURST", "IDE 16 req/s  |  agent input 1,024"),
              ("40–60 s · LONGER INPUT", "IDE 4 req/s  |  agent input 4,096"),
              ("60–80 s · RETURN", "IDE 4 req/s  |  agent input 1,024")]
    for i, (title, body) in enumerate(phases):
        x = i * .25
        band.add_patch(FancyBboxPatch((x + .003, .13), .241, .78, boxstyle="round,pad=0.004,rounding_size=0.02",
                                     facecolor=LIGHT if i % 2 == 0 else "#DFEAF4", edgecolor="none"))
        band.text(x + .014, .66, title, size=10, weight="bold")
        band.text(x + .014, .35, body, size=9, color=MUTED)
    labels = ["Fixed 1", "Threshold 1", "Threshold 2", "Fixed 2"]
    colors = [BLUE if r["policy"] == "fixed" else ORANGE for r in runs]
    for pos, key, title, ymax in [([.08, .405, .385, .245], "ide_p95_ms", "IDE p95 (ms) · 1,000 ms target met in every trial", 390),
                                 ([.565, .405, .37, .245], "agent_steps_per_min_per_session", "Agent steps / active session / minute", 37)]:
        ax = fig.add_axes(pos)
        values = [r[key] for r in runs]
        ax.bar(np.arange(4), values, color=colors, width=.62)
        ax.set_ylim(0, ymax)
        ax.set_xticks(np.arange(4), labels, fontsize=10)
        ax.set_title(title, loc="left", fontsize=11, pad=14)
        for i, value in enumerate(values):
            ax.text(i, value + ymax * .025, f"{value:.1f}", ha="center", weight="bold", size=11)
        style(ax)
    ax = fig.add_axes([.08, .19, .855, .115])
    for repeat, linestyle, alpha in [(0, "-", 1), (1, "--", .65)]:
        path = root / "experiment_2" / "results" / "runs" / f"repeat-{repeat:02d}-threshold" / "decisions.jsonl"
        changes = [r for r in map(json.loads, path.read_text().splitlines()) if r["changed"]]
        times = [0] + [r["at_s"] for r in changes] + [80]
        caps = [settings["initial_agent_limit"]] + [r["after_action"]["agent_limit"] for r in changes]
        ax.step(times, caps + [caps[-1]], where="post", color=ORANGE, linestyle=linestyle, alpha=alpha,
                lw=2.5, label=f"Threshold {repeat + 1}")
    ax.plot([0, 80], [4, 4], color=BLUE, linestyle="--", linewidth=2, label="Fixed, both trials")
    ax.set_xlim(0, 80)
    ax.set_ylim(2, 14)
    ax.set_yticks([4, 8, 12])
    ax.set_xticks([0, 10, 20, 40, 60, 80])
    ax.set_xlabel("Elapsed seconds", fontsize=10)
    ax.set_ylabel("Agent cap", fontsize=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1, 1.51), frameon=False, ncol=3, fontsize=9)
    style(ax)
    note(fig, "Same planned trace, seed history and cache reset; actual agent arrivals depend on predecessor completion.\n"
              "Zero failures or IDE SLO violations. ≈30 steps/session/min is the offered-load ceiling; only two repeats.", y=.095)
    return fig


def capacity_figure(root):
    data = read(root / "experiment_3" / "results" / "capacity.json")["points"]
    settings = read(root / "experiment_1" / "results" / "selection.json")["settings"]
    fig = canvas(3, "What happens as more agent sessions arrive?",
                 "3 session counts × 2 policies = 6 synthetic runs. Fixed backend; IDE traffic stays at 4 req/s.")
    flow(fig, [("Hold IDE traffic constant", "512 input → 16 output tokens\nSame seed and cancellation schedule"),
               ("Increase agent sessions", "4 → 8 → 16 sessions\n2,048 input → 128 output tokens"),
               ("Compare both policies", "15 s arrivals per run, then drain\nLatency + progress + failure constraints")])
    for position, key, title, ymax in [([.08, .245, .385, .39], "ide_p95_ms", "IDE end-to-end p95 (ms)", 1100),
                                      ([.565, .245, .37, .39], "agent_steps_per_min_per_session", "Agent steps / active session / minute", 37)]:
        ax = fig.add_axes(position)
        for policy, color, marker in [("fixed", BLUE, "o"), ("threshold", ORANGE, "s")]:
            rows = sorted([p for p in data if p["policy"] == policy], key=lambda p: p["offered_sessions"])
            x = [r["offered_sessions"] for r in rows]
            y = [r["summary"][key] for r in rows]
            ax.plot(x, y, marker=marker, markersize=8, linewidth=2.3, color=color, label=policy.capitalize())
            for xi, yi in zip(x, y):
                offset = 13 if policy == "fixed" else -20
                if key == "agent_steps_per_min_per_session" and xi != 4:
                    offset = -20 if policy == "fixed" else 13
                ax.annotate(f"{yi:.1f}", (xi, yi), xytext=(0, offset), textcoords="offset points",
                            ha="center", size=10, weight="bold", color=color)
        target = settings["ide_p95_slo_ms"] if key == "ide_p95_ms" else settings["min_agent_steps_per_min"]
        ax.axhline(target, color=RED, linestyle="--", linewidth=1.5)
        ax.text(.02, .94 if key == "ide_p95_ms" else .08,
                "IDE target ≤1,000 ms" if key == "ide_p95_ms" else "Required minimum: 2 per session", transform=ax.transAxes,
                color=RED, size=10, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2})
        ax.set_xlim(2.5, 17.5)
        ax.set_ylim(0, ymax)
        ax.set_xticks([4, 8, 16])
        ax.set_xlabel("Offered agent sessions")
        ax.set_title(title, loc="left", fontsize=12, pad=15)
        style(ax)
        ax.legend(loc="upper right", frameon=False, bbox_to_anchor=(1, .9 if key == "ide_p95_ms" else .83))
    all_feasible = all(p["feasible"] for p in data)
    fig.text(.055, .155, "ALL 6 TESTED POINTS MET THE CONSTRAINTS" if all_feasible else "SEE RECORDED FEASIBILITY FOR EACH POINT",
             color=TEAL, weight="bold", size=13)
    note(fig, "No failed requests. The minimum progress check also passed for every individual session.\n"
              "16 is the largest tested session count, not the GPU capacity limit. One short run per policy at each point.", y=.10)
    return fig


def quality_figure(root, selection):
    candidates = selection["calibration"]
    checks = [read(root / "experiment_4" / "results" / c["name"] / "quality.json") for c in candidates]
    matrix = np.array([[int(row["expression_match"]) for row in q["results"]] for q in checks])
    fig = canvas(4, "Does the output pass a tiny code smoke check?",
                 "4 handwritten Python completions × 8 configurations = 32 probes. A conservative selection gate only.")
    flow(fig, [("Complete four expressions", "Add / square / empty list / first item\nGreedy decoding; at most 32 tokens"),
               ("Compare syntax trees", "Parse the returned Python expression\nCompare against the expected AST"),
               ("Apply a pilot quality gate", "Compare each score to BF16 reference\nNot a functional coding benchmark")])
    ax = fig.add_axes([.245, .28, .425, .36])
    ax.imshow(matrix, aspect="auto", cmap=ListedColormap([LIGHT, TEAL]), vmin=0, vmax=1, interpolation="nearest")
    ax.set_xticks(range(4), ["Add\na + b", "Square\nx * x", "Empty\nlen(items) == 0", "First\nitems[0]"], fontsize=10)
    ax.xaxis.tick_top()
    ax.set_yticks(range(8), [row_label(c) for c in candidates], fontsize=10)
    ax.tick_params(length=0, pad=9)
    ax.set_xticks(np.arange(-.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=3)
    ax.tick_params(which="minor", bottom=False, left=False)
    fig.text(.055, .65, "PREFIX  |  KV  |  BATCH TOKENS", size=9, weight="bold", color=MUTED)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            yes = bool(matrix[i, j])
            ax.text(j, i, "match" if yes else "different", ha="center", va="center", fontsize=10,
                    color="white" if yes else MUTED, weight="bold" if yes else "normal")
    score = fig.add_axes([.755, .33, .18, .31])
    counts = [float(np.mean([matrix[i].sum() for i, c in enumerate(candidates) if c["engine"]["kv_cache_dtype"] == dtype]))
              for dtype in ("auto", "fp8_e4m3")]
    score.bar([0, 1], counts, width=.6, color=[BLUE, ORANGE])
    score.set_xticks([0, 1], ["BF16 KV", "FP8 KV"])
    score.set_ylim(0, 4.5)
    score.set_yticks([0, 1, 2, 3, 4])
    score.set_title("Matches per configuration", loc="left", fontsize=11, pad=15)
    for i, value in enumerate(counts):
        score.text(i, value + .14, f"{value:g} / 4", ha="center", weight="bold", size=14)
    style(score)
    score.text(.5, -.22, "Same score across all four\nconfigurations of each KV format", ha="center", transform=score.transAxes,
               color=MUTED, fontsize=9)
    fig.text(.055, .185, "This measures exact expression structure, not whether arbitrary code is correct.", size=13, weight="bold")
    note(fig, "Example: “0 == len(items)” was marked different from “len(items) == 0”, although they are equivalent here.\n"
              "BF16 scored 2/4 and FP8 1/4 in this check. These four cases do not establish general coding quality.")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/figures"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent
    selection = read(root / "experiment_1" / "results" / "selection.json")
    figures = [configuration_figure(selection), controller_figure(root),
               capacity_figure(root), quality_figure(root, selection)]
    for number, fig in enumerate(figures, 1):
        fig.savefig(args.out / f"experiment_{number}.png", dpi=180, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
