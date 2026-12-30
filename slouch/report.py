"""Compares the upright and slouched clips: table, plots and a plain verdict."""

import numpy as np

from . import measures
from .pose import SPINE

# Fixed before any clip was recorded.
SEPARATES, PARTLY = 0.05, 0.20  # share of frames the best cutoff gets wrong
COLORS = {"upright": "#257de0", "slouched": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


def verdict(error, change, slouch_sign):
    if np.isnan(error):
        return "no data"
    if error > PARTLY:
        return "does not separate"
    result = "separates" if error <= SEPARATES else "partly separates"
    if slouch_sign and np.sign(change) != slouch_sign:
        result += ", but in the wrong direction"
    return result


def _stats(values):
    good = values[np.isfinite(values)]
    return (np.nan, np.nan, 0) if len(good) == 0 else (good.mean(), good.std(), len(good))


def compare(upright, slouched):
    rows = {}
    for name, m in measures.MEASURES.items():
        a, b = upright.values[name], slouched.values[name]
        (mean_a, sd_a, n_a), (mean_b, sd_b, n_b) = _stats(a), _stats(b)
        error = measures.cutoff_error(a, b)
        rows[name] = dict(
            mean_a=mean_a, sd_a=sd_a, mean_b=mean_b, sd_b=sd_b, change=mean_b - mean_a,
            overlap=measures.overlap(a, b), error=error,
            skipped_a=1 - n_a / len(a), skipped_b=1 - n_b / len(b),
            verdict=verdict(error, mean_b - mean_a, m.slouch_sign),
        )
    return dict(sorted(rows.items(), key=lambda row: np.nan_to_num(row[1]["error"], nan=1)))  # best first


def _name(m):
    return m.label + (" *" if m.chosen_later else "")


def _jitter(clip, name):
    steps = np.linalg.norm(np.diff(clip.raw[name], axis=0), axis=1)
    return np.nanmedian(steps) if np.isfinite(steps).any() else np.nan


def write(upright, slouched, forward, side, path):
    rows = compare(upright, slouched)
    clips = (upright, slouched)
    lines = [
        "# Upright vs slouched", "",
        f"You face {'right' if forward > 0 else 'left'} in the picture, so the {side} ear, shoulder and hip are used.", "",
        "| Measure | Upright mean ± SD | Slouched mean ± SD | Change | Overlap | Best cutoff wrong | Skipped (upright / slouched) | Verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, r in rows.items():
        m = measures.MEASURES[name]
        d = 1 if m.unit else 3
        lines.append(
            f"| {_name(m)} | {r['mean_a']:.{d}f}{m.unit} ± {r['sd_a']:.{d}f} | {r['mean_b']:.{d}f}{m.unit} ± {r['sd_b']:.{d}f} "
            f"| {r['change']:+.{d}f}{m.unit} | {r['overlap']:.0%} | {r['error']:.0%} | {r['skipped_a']:.0%} / {r['skipped_b']:.0%} | {r['verdict']} |"
        )
    lines += [
        "", "Overlap is the shared area of the two distributions. Best cutoff wrong is the share of frames "
        f"misjudged by the best single cutoff, where 50% is a coin flip. Up to {SEPARATES:.0%} counts as separating, "
        f"up to {PARTLY:.0%} as partly. Positive angles are forward.", "",
        "\\* Added after looking at the recordings of 2026-12-29, so results on those are optimistic.", "",
        "## Leaning", "",
        "| Clip | Time leaning forward | Average forward lean | Time leaning back | Average backward lean |", "|---|---|---|---|---|",
    ]
    for c in clips:
        trunk = c.values["trunk"][np.isfinite(c.values["trunk"])]
        parts = [(np.mean(p > 0), p[p > 0].mean() if (p > 0).any() else 0) for p in (trunk, -trunk)] if len(trunk) else [(np.nan, np.nan)] * 2
        lines.append(f"| {c.label} | {parts[0][0]:.0%} | {parts[0][1]:.1f}° | {parts[1][0]:.0%} | {parts[1][1]:.1f}° |")

    lines += [
        "", "## Points", "",
        "Jitter is the typical movement between neighboring frames before smoothing. Shift is how far the "
        "point's average position moved between the clips.", "",
        "| Point | Confidence (upright / slouched) | Skipped (upright / slouched) | Jitter | Shift |", "|---|---|---|---|---|",
    ]
    for name in ["ear", "shoulder", "hip", *SPINE]:
        skipped = [1 - c.ok[name].mean() for c in clips]
        seen = all(c.ok[name].any() for c in clips)
        shift = np.linalg.norm(np.nanmean(slouched.points[name], 0) - np.nanmean(upright.points[name], 0)) if seen else np.nan
        lines.append(
            f"| {name} | {upright.confidence[name]:.2f} / {slouched.confidence[name]:.2f} | {skipped[0]:.0%} / {skipped[1]:.0%} "
            f"| {np.nanmax([_jitter(c, name) for c in clips] + [0]):.1f} px | {shift:.0f} px |"
        )
    lines += ["", "## Frames", "", "| Clip | Frames | Frames missing any needed point | Camera | Longest gap | Pose model alone |", "|---|---|---|---|---|---|"]
    for c in clips:
        complete = np.logical_and.reduce([c.ok[n] for n in measures.NEEDED])
        lines.append(
            f"| {c.label} | {len(c.t)} | {np.sum(~complete)} ({np.mean(~complete):.0%}) | {c.camera_fps:.1f} fps "
            f"| {np.diff(c.t).max():.2f} s | {c.model_fps:.0f} fps |"
        )
    path.write_text("\n".join(lines) + "\n")
    return rows


def _style(ax):
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c2c2c2")
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _grid(plt, rows, columns, row_height):
    lines = -(-len(rows) // columns)
    figure, axes = plt.subplots(lines, columns, figsize=(12, row_height * lines), constrained_layout=True)
    for ax in axes.flat[len(rows):]:
        ax.set_visible(False)
    return figure, axes


def plot(upright, slouched, rows, folder):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    clips = (upright, slouched)
    figure, axes = _grid(plt, rows, 3, 3.3)
    for ax, name in zip(axes.flat, rows):
        m = measures.MEASURES[name]
        _style(ax)
        data = [c.values[name][np.isfinite(c.values[name])] for c in clips]
        if all(map(len, data)):
            edges = np.histogram_bin_edges(np.concatenate(data), 40)
            for clip, v in zip(clips, data):
                weights = np.full(len(v), 100 / len(v))
                ax.hist(v, edges, weights=weights, color=COLORS[clip.label], alpha=0.35)
                ax.hist(v, edges, weights=weights, color=COLORS[clip.label], histtype="step", linewidth=1.6, label=clip.label)
        ax.set_title(f"{_name(m)}\n{rows[name]['overlap']:.0%} overlap, best cutoff {rows[name]['error']:.0%} wrong\n{rows[name]['verdict']}", fontsize=10, color=INK, loc="left")
        ax.set_xlabel(m.axis, fontsize=8, color=MUTED)
        ax.set_ylabel("% of frames", fontsize=8, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=2, frameon=False, labelcolor=INK)
    figure.savefig(folder / "distributions.png", dpi=130)
    plt.close(figure)

    figure, axes = _grid(plt, rows, 2, 2.6)
    for ax, name in zip(axes.flat, rows):
        m = measures.MEASURES[name]
        _style(ax)
        for clip in clips:
            ax.plot(clip.t, clip.values[name], color=COLORS[clip.label], linewidth=1.5, label=clip.label)
        ax.set_title(_name(m), fontsize=10, color=INK, loc="left")
        ax.set_ylabel("degrees" if m.unit else m.axis, fontsize=8, color=MUTED)
        ax.tick_params(labelbottom=True)
    for ax in axes.flat[len(rows) - 2:len(rows)]:
        ax.set_xlabel("seconds into the clip (gaps are skipped frames)", fontsize=8, color=MUTED)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper right", ncols=2, frameon=False, labelcolor=INK)
    figure.savefig(folder / "over_time.png", dpi=130)
    plt.close(figure)
