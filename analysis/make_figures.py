"""Generate every figure in the manuscript.

All eight figures are drawn with matplotlib from the committed result files and
the datasets. None is hand-drawn and none is produced by a generative model,
which the assignment requires explicitly.

  Figure 1  motivation: where the energy is, and what a low-pass model loses
  Figure 2  the spectral argument          (analysis/theory.py)
  Figure 3  architecture and workflow
  Figure 4  accuracy against horizon
  Figure 5  per-band spectral error
  Figure 6  qualitative forecasts
  Figure 7  what the decomposition learned
  Figure 8  efficiency, scaling and the critical-difference diagram

Figures whose inputs are missing are skipped with a message rather than drawn
from placeholder numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as stats_module
from . import style
from .aggregate import (BAND_NAMES, DATASET_LABELS, DATASET_ORDER, FIG_DIR,
                        HORIZONS, MODEL_LABELS, MODEL_ORDER, ROOT,
                        aggregate_seeds, load_runs, main_runs, pivot_metric)
from .dataset_facts import DATASET_FACTS


# --------------------------------------------------------------------------
# Figure 1: motivation
# --------------------------------------------------------------------------
def figure1_motivation() -> str | None:
    """Energy by frequency in each dataset, and what a one-pole filter keeps."""
    import matplotlib.pyplot as plt
    from src.config import load_config
    from src.data.dataset import load_train_series

    style.apply()
    # The spectrum needs width to show five decades, the other two panels do
    # not, so (a) takes the full row and (b) and (c) share the one below.
    fig, panels = plt.subplot_mosaic([["a", "a"], ["b", "c"]],
                                     figsize=(style.PAGE_WIDTH, 5.9))
    axes = [panels["a"], panels["b"], panels["c"]]

    # (a) Welch spectra of the four training splits, normalised to unit area.
    ax = axes[0]
    drawn = 0
    for key, colour in zip(DATASET_ORDER, ["#2166ac", "#67a9cf", "#ef8a62", "#b2182b"]):
        try:
            cfg = load_config(key, "famamba", pred_len=96, seed=2021)
            series = load_train_series(cfg)
        except FileNotFoundError:
            continue
        from scipy.signal import welch

        series = (series - series.mean(axis=0)) / (series.std(axis=0) + 1e-8)
        freqs, power = welch(series[:, -1], nperseg=min(2048, len(series) // 4))
        ax.loglog(freqs[1:], power[1:] / power[1:].sum(), color=colour,
                  label=DATASET_LABELS[key], lw=1.2)
        drawn += 1
    if not drawn:
        plt.close(fig)
        return None
    for period, label in [(24, "24 h"), (168, "1 wk")]:
        ax.axvline(1.0 / period, color="0.6", lw=0.7, ls=":")
    ax.set_xlabel("frequency (cycles/sample)")
    ax.set_ylabel("normalised power")
    ax.set_title("(a) Energy is concentrated at low frequency, "
                 "but seasonal peaks sit well above it")
    ax.legend(ncol=4, fontsize=8)
    style.tidy(ax)

    # (b) The same spectra summarised into the four PBSE bands. Grouped rather
    # than stacked: on a log axis a stack is unreadable, because the trend bar
    # swamps the three bands the paper is actually about.
    ax = axes[1]
    theory_path = ROOT / "results" / "theory" / "theory.json"
    if theory_path.exists():
        bands = json.loads(theory_path.read_text())["M5_dataset_band_energy"]
        keys = list(bands)
        positions = np.arange(len(keys))
        width = 0.8 / len(BAND_NAMES)
        for index, band in enumerate(BAND_NAMES):
            values = [max(bands[k].get(band, 0.0), 1e-6) for k in keys]
            ax.bar(positions + index * width, values, width, label=band,
                   color=style.BAND_COLOURS[index], edgecolor="white", linewidth=0.5)
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 3.0)
        ax.set_xticks(positions + 0.4 - width / 2)
        ax.set_xticklabels([DATASET_LABELS[k] for k in keys], rotation=20,
                           ha="right")
        ax.set_ylabel("share of total energy")
        ax.set_title("(b) The non-trend bands hold a few per cent\n"
                     "of the energy, and almost all of the shape")
        ax.legend(ncol=4, loc="upper center", fontsize=7.5,
                  columnspacing=1.0, handlelength=1.2, handletextpad=0.4)
    style.tidy(ax)

    # (c) What a real one-pole filter with lookback-length memory passes.
    ax = axes[2]
    theta = np.linspace(1e-3, np.pi, 1024)
    radius = math.exp(-1.0 / 96)
    gain = 1.0 / np.sqrt(1 - 2 * radius * np.cos(theta) + radius**2)
    gain = gain / gain[0]
    ax.semilogy(theta, gain, color=style.CONTROL, label="real pole, memory 96")
    ax.fill_between(theta, 1e-3, gain, color=style.CONTROL, alpha=0.12)
    for period, label, spot in [(144, "Weather daily", (1.3, 3e-2)),
                                (24, "ETTh1 daily", (1.5, 2e-3))]:
        omega = 2 * np.pi / period
        ax.axvline(omega, color="0.4", lw=0.8, ls=":")
        value = 1.0 / np.sqrt(1 - 2 * radius * np.cos(omega) + radius**2)
        value /= (1.0 / (1 - radius))
        ax.annotate(f"{label}\n{20*np.log10(value):.0f} dB", xy=(omega, value),
                    xytext=spot, fontsize=7.5, va="center", ha="left",
                    arrowprops=dict(arrowstyle="->", lw=0.7, color="0.4"))
    ax.set_ylim(1e-4, 4)
    ax.set_xlabel(r"$\theta$ (rad/sample)")
    ax.set_ylabel("gain relative to DC")
    ax.set_title("(c) A real-pole SSM spanning the lookback\n"
                 "attenuates those peaks by 10-30 dB")
    ax.legend(loc="upper right", fontsize=7.5)
    style.tidy(ax)

    fig.tight_layout()
    return style.save(fig, FIG_DIR / "fig1_motivation.png")


# --------------------------------------------------------------------------
# Figure 3: architecture
# --------------------------------------------------------------------------
def figure3_architecture() -> str:
    """The methodology diagram: data flow from raw window to forecast."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    style.apply()
    # Three stacked stages rather than one 13-inch strip. The page is 6.6 in
    # wide whatever the diagram wants, and a strip that wide arrives at half
    # scale with 4 pt labels.
    fig, ax = plt.subplots(figsize=(style.PAGE_WIDTH, 6.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.grid(False)

    def box(x, y, w, h, text, face, edge="#333333", size=8, weight="normal"):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.6,rounding_size=1.4",
            facecolor=face, edgecolor=edge, linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=size, weight=weight, linespacing=1.45)
        return (x, y, w, h)

    def arrow(start, end, style_="-|>", colour="#444444", rad=0.0, lw=1.1):
        ax.add_patch(FancyArrowPatch(
            start, end, arrowstyle=style_, mutation_scale=11, lw=lw,
            color=colour, connectionstyle=f"arc3,rad={rad}",
            shrinkA=1, shrinkB=1))

    pale, band, ours, head = "#eef3f8", "#dceaf5", "#cfe0ef", "#f3e6e6"

    # --- heading and the two sentences a reader needs before the boxes ---
    ax.text(0, 98.5, "Frequency-Aware Mamba (FAMamba)", fontsize=11, weight="bold")
    ax.text(0, 95.2,
            "Shaded blue: the two contributions. Everything else is standard. "
            "Band $k$ receives only the\n"
            "spectral content of its own band, and its poles sit on the unit "
            "circle at that band's centre\n"
            "frequency, so memory length and passband are set by separate "
            "parameters.",
            fontsize=7.4, color="#333333", linespacing=1.45, va="top")

    # --- input and normalisation ---
    box(10, 73, 33, 11,
        "Input window\n" r"$X \in \mathbb{R}^{L \times V}$,  L = 96", pale)
    box(53, 73, 28, 11, "RevIN\ninstance normalise", pale)
    arrow((43, 78.5), (53, 78.5))

    # --- decomposition ---
    box(30, 55, 40, 14,
        "Learnable Spectral Decomposition\n"
        r"$M_k = \mathrm{softmax}_k\!\left(\frac{-(f-c_k)^2}{2s_k^2}\right)$"
        "\npartition of unity over rFFT bins",
        band, size=7.4)
    arrow((67, 73), (57, 69), rad=-0.22)
    ax.text(14, 62, "learned centres\n$c_k$, widths $s_k$", ha="center",
            va="center", fontsize=7.2, style="italic", color="#444444")
    ax.text(86, 62, "one selective scan\nper band, $O(L)$ work", ha="center",
            va="center", fontsize=7.2, style="italic", color="#444444")

    # --- the three band branches, side by side under the decomposition ---
    branch_x = [1, 35, 69]
    labels = [
        ("Trend branch  ($k=0$, DC)",
         "real poles, " r"$\lambda=-\alpha$" "\n(long memory,\nno resonance)"),
        ("Seasonal branch  $k=1$",
         "BR-S6: " r"$\bar\lambda = e^{-\Delta_t\alpha}e^{j\omega_1}$"
         "\n" r"$\omega_1$ tied to $c_1$"),
        ("Seasonal branch  $k=2$",
         "BR-S6: " r"$\bar\lambda = e^{-\Delta_t\alpha}e^{j\omega_2}$"
         "\n" r"$\omega_2$ tied to $c_2$"),
    ]
    for index, (x, (title, body)) in enumerate(zip(branch_x, labels)):
        face = head if index == 0 else ours
        box(x, 33, 30, 15, f"{title}\n{body}", face, size=7.3)
        arrow((50, 55), (x + 15, 48), rad=0.18 * (1 if x < 35 else -1) if x != 35 else 0)

    # --- fusion, head, denormalisation ---
    box(2, 14, 29, 12,
        "Band fusion\nstatic logits $\\times$ content gate", band, size=7.4)
    # The two right-hand branches bow *under* the row on their way to fusion;
    # curving them the other way routes them straight through the k=1 box.
    for (x, target, rad) in [(branch_x[0], 10, 0.0), (branch_x[1], 17, -0.10),
                             (branch_x[2], 24, -0.14)]:
        arrow((x + 15, 33), (target, 26), rad=rad)

    box(36, 14, 24, 12, "Linear head\n" r"$\to H$ steps", pale)
    arrow((31, 20), (36, 20))
    box(65, 14, 29, 12, "RevIN\ndenormalise  " r"$\hat Y$", pale)
    arrow((60, 20), (65, 20))

    # --- the loss, shown as a separate path so it is clearly training-only ---
    box(28, 0, 46, 10,
        "Loss  " r"$\mathcal{L} = \mathrm{MSE} + \lambda\,\mathcal{L}_{\mathrm{spec}}$"
        "\n" r"$\mathcal{L}_{\mathrm{spec}}$: band-normalised $L_1$ on $|\mathcal{F}|$",
        "#f7f2e7", size=7.4)
    arrow((79, 14), (74, 7), colour="#8a7a55", rad=0.25)
    ax.text(88, 8, "training\nonly", fontsize=7, color="#8a7a55",
            ha="center", style="italic")

    return style.save(fig, FIG_DIR / "fig3_architecture.png")


# --------------------------------------------------------------------------
# Figure 4: accuracy against horizon
# --------------------------------------------------------------------------
def figure4_main(agg: pd.DataFrame) -> str | None:
    import matplotlib.pyplot as plt

    if agg.empty:
        return None
    style.apply()
    table = pivot_metric(agg, "mse_mean")
    if table.empty:
        return None

    present = [k for k in DATASET_ORDER
               if k in table.index.get_level_values("dataset")]
    # Two columns rather than one long strip: four panels in a row have to be
    # shrunk to a quarter of the page each, and the axis labels stop being
    # legible well before the curves do.
    ncols = 2 if len(present) > 2 else len(present)
    nrows = math.ceil(len(present) / ncols)
    fig, grid = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(style.PAGE_WIDTH, 2.6 * nrows + 0.5))
    axes = grid.ravel()
    for ax in axes[len(present):]:
        ax.axis("off")
    for ax, key in zip(axes, present):
        block = table.loc[key]
        for model in [m for m in MODEL_ORDER if m in block.columns]:
            values = block[model]
            ours = model == "famamba"
            ax.plot(values.index, values.values, marker="o", ms=4,
                    color=style.PALETTE[model], label=MODEL_LABELS[model],
                    lw=2.0 if ours else 1.2, zorder=3 if ours else 2,
                    ls="-" if ours else "--", alpha=1.0 if ours else 0.85)
        ax.set_title(DATASET_LABELS[key])
        ax.set_xlabel("forecast horizon")
        ax.set_xticks(HORIZONS)
        ax.set_ylabel("test MSE")
        style.tidy(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return style.save(fig, FIG_DIR / "fig4_main_results.png")


# --------------------------------------------------------------------------
# Figure 5: per-band spectral error
# --------------------------------------------------------------------------
def figure5_pbse(agg: pd.DataFrame) -> str | None:
    """Where in the spectrum each model's error lives."""
    import matplotlib.pyplot as plt

    if agg.empty or "pbse_high" not in agg.columns:
        return None
    style.apply()
    grouped = agg.groupby(["dataset", "model"], as_index=False)[
        [f"pbse_{b}" for b in BAND_NAMES] + ["hfrr_high"]].mean()
    present = [k for k in DATASET_ORDER if k in set(grouped["dataset"])]
    if not present:
        return None

    # One cell per dataset plus the retention panel, wrapped onto two rows so
    # each keeps enough width for its four band labels.
    ncols = 3 if len(present) + 1 > 4 else 2
    nrows = math.ceil((len(present) + 1) / ncols)
    fig, grid = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(style.PAGE_WIDTH, 2.7 * nrows + 0.4))
    axes = grid.ravel()
    for ax in axes[len(present) + 1:]:
        ax.axis("off")

    for ax, key in zip(axes, present):
        block = grouped[grouped["dataset"] == key]
        models = [m for m in MODEL_ORDER if m in set(block["model"])]
        width = 0.8 / max(len(models), 1)
        positions = np.arange(len(BAND_NAMES))
        for index, model in enumerate(models):
            row = block[block["model"] == model].iloc[0]
            values = [row[f"pbse_{b}"] for b in BAND_NAMES]
            ax.bar(positions + index * width, values, width,
                   color=style.PALETTE[model], label=MODEL_LABELS[model],
                   edgecolor="white", linewidth=0.4)
        # PBSE of 1 is the no-skill line: equal to predicting zero in that band.
        ax.axhline(1.0, color="0.35", lw=0.9, ls=":")
        ax.set_xticks(positions + 0.4 - width / 2)
        ax.set_xticklabels(BAND_NAMES)
        ax.set_title(DATASET_LABELS[key])
        ax.set_xlabel("frequency band")
        ax.set_ylabel("per-band spectral error")
        style.tidy(ax)

    # Final panel: high-band retention, where below 1 means over-smoothing.
    ax = axes[len(present)]
    models = [m for m in MODEL_ORDER if m in set(grouped["model"])]
    for index, model in enumerate(models):
        values = grouped[grouped["model"] == model]["hfrr_high"]
        ax.bar(index, values.mean(), 0.65, color=style.PALETTE[model],
               edgecolor="white", linewidth=0.4)
    ax.axhline(1.0, color="0.35", lw=0.9, ls=":")
    ax.text(len(models) - 0.5, 1.02, "signal energy", fontsize=7,
            color="0.35", ha="right")
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_LABELS[m].split(" (")[0] for m in models],
                       rotation=35, ha="right")
    ax.set_ylabel("high-band retention ratio")
    ax.set_title("Over-smoothing\n(below the line = too smooth)")
    style.tidy(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    spare = axes[len(present) + 1] if len(axes) > len(present) + 1 else None
    if spare is not None:
        # The grid leaves one cell empty; the legend belongs in it rather than
        # in a band of white space under the figure.
        spare.legend(handles, labels, loc="center", frameon=False, fontsize=8.5)
        fig.tight_layout()
    else:
        fig.legend(handles, labels, loc="lower center", ncol=3,
                   bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=(0, 0.09, 1, 1))
    return style.save(fig, FIG_DIR / "fig5_pbse.png")


# --------------------------------------------------------------------------
# Figure 6: qualitative forecasts
# --------------------------------------------------------------------------
def figure6_qualitative() -> str | None:
    """Ground truth against predictions, for the models that saved them."""
    import matplotlib.pyplot as plt

    runs = ROOT / "results" / "runs"
    available = {}
    for path in runs.glob("*_pred.npz"):
        stem = path.name.replace("_pred.npz", "")
        for model in ["famamba", "vanilla_mamba", "dlinear", "patchtst", "itransformer"]:
            if f"_{model}_" in stem:
                available.setdefault(stem.split("_")[0], {})[model] = path
    if not available:
        return None

    style.apply()
    datasets = list(available)[:2]
    # Stacked, not side by side: these are 96-step traces whose point is the
    # wiggle, and halving their width is exactly what hides it.
    rows = 2 * len(datasets)
    fig, column = plt.subplots(rows, 1, squeeze=False,
                               figsize=(style.PAGE_WIDTH, 2.25 * rows))
    axes = [[column[2 * d][0], column[2 * d + 1][0]] for d in range(len(datasets))]

    for row, dataset in enumerate(datasets):
        paths = available[dataset]
        reference = np.load(next(iter(paths.values())))
        true = reference["true"]
        # Two windows: one typical, one where the signal is most oscillatory,
        # which is where a low-pass model should visibly fail.
        energy = np.abs(np.diff(true[:, :, -1], axis=1)).sum(axis=1)
        picks = [int(np.argsort(energy)[len(energy) // 2]), int(np.argmax(energy))]

        for col, (index, caption) in enumerate(zip(picks, ["typical window",
                                                           "most oscillatory window"])):
            ax = axes[row][col]
            ax.plot(true[index, :, -1], color="0.15", lw=1.6, label="ground truth")
            for model, path in paths.items():
                pred = np.load(path)["pred"]
                ax.plot(pred[index, :, -1], color=style.PALETTE[model],
                        lw=1.5 if model == "famamba" else 1.0,
                        ls="-" if model == "famamba" else "--",
                        label=MODEL_LABELS[model], alpha=0.95)
            ax.set_title(f"({'ab'[col]}) {dataset} - {caption}")
            ax.set_xlabel("step ahead")
            ax.set_ylabel("standardised value")
            style.tidy(ax)

    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    return style.save(fig, FIG_DIR / "fig6_qualitative.png")


# --------------------------------------------------------------------------
# Figure 7: what the decomposition learned
# --------------------------------------------------------------------------
def _initial_centres(record: dict) -> list[float]:
    """Where the bands started, recomputed from the run's own configuration.

    The run records store where the bands ended up but not where they began.
    The starting point is a deterministic function of the training split, so
    it is recovered by calling the same helper training called rather than
    being approximated here; a dataset that cannot be loaded simply yields no
    hollow markers.
    """
    from src.config import Config
    from src.train import _initial_band_centres

    try:
        centres = _initial_band_centres(Config(record["config"]))
    except Exception:
        return []
    return [] if centres is None else [float(c) for c in centres]


def figure7_interpretability() -> str | None:
    """Learned band centres and pole placement, read back from the run records."""
    import matplotlib.pyplot as plt

    records = []
    for path in sorted((ROOT / "results" / "runs").glob("*famamba*.json")):
        payload = json.loads(path.read_text())
        if payload.get("bands"):
            records.append(payload)
    if not records:
        return None

    style.apply()
    # (a) carries four dataset rows on a symlog axis and needs the full width;
    # (b) and (c) are compact enough to share the row beneath it.
    fig, panels = plt.subplot_mosaic([["a", "a"], ["b", "c"]],
                                     figsize=(style.PAGE_WIDTH, 5.7))
    axes = [panels["a"], panels["b"], panels["c"]]

    # (a) Where each dataset's bands settled, against the periodogram start.
    ax = axes[0]
    missing_initial = []
    for index, key in enumerate(DATASET_ORDER):
        matching = [r for r in records if str(r["dataset"]).lower() == key]
        if not matching:
            continue
        bands = matching[0]["bands"]
        centres = bands.get("centres") or []
        initial = _initial_centres(matching[0])
        if not initial:
            missing_initial.append(key)
        for position, centre in enumerate(centres):
            ax.scatter(centre, index, s=45, color=style.BAND_COLOURS[position % 4],
                       zorder=3, edgecolor="white", linewidth=0.6)
        for centre in initial:
            ax.scatter(centre, index, s=45, facecolor="none",
                       edgecolor="0.45", zorder=2, linewidth=0.9)
        for period in DATASET_FACTS[key]["periods"]:
            ax.axvline(1.0 / period, color="0.8", lw=0.6, ls=":", zorder=1)
    ax.set_yticks(range(len(DATASET_ORDER)))
    ax.set_yticklabels([DATASET_LABELS[k] for k in DATASET_ORDER])
    ax.set_xlabel("normalised frequency")
    ax.set_xscale("symlog", linthresh=1e-2)
    ax.set_title("(a) Learned band centres (filled)\nversus initialisation (hollow)")
    style.tidy(ax)
    # The hollow markers are recomputed from the training split, so without the
    # datasets the panel still draws but loses the comparison its caption
    # promises and Section 4.5 argues from. Say so rather than emit a figure
    # that looks complete.
    if missing_initial:
        print(f"  warning: fig7(a) has no initialisation markers for "
              f"{', '.join(missing_initial)}; run python -m src.data.download --all")

    # (b) Band widths, which control how selective each branch is.
    ax = axes[1]
    # Bars are grouped by dataset with one tick per dataset rather than one per
    # bar: four datasets times three bands is more labels than the panel width
    # can show, and the band a bar belongs to is already given by its colour.
    positions, widths, colours, ticks = [], [], [], []
    cursor = 0
    for key in DATASET_ORDER:
        matching = [r for r in records if str(r["dataset"]).lower() == key]
        band_widths = matching[0]["bands"].get("widths") if matching else None
        if not band_widths:
            continue
        for position, width in enumerate(band_widths):
            positions.append(cursor + position)
            widths.append(width)
            colours.append(style.BAND_COLOURS[position % 4])
        ticks.append((cursor + (len(band_widths) - 1) / 2, DATASET_LABELS[key]))
        cursor += len(band_widths) + 1  # a blank slot separates the groups
    if widths:
        ax.bar(positions, widths, color=colours, edgecolor="white", linewidth=0.5)
        ax.set_xticks([t for t, _ in ticks])
        ax.set_xticklabels([label for _, label in ticks], fontsize=8)
    ax.set_ylabel("band width (normalised frequency)")
    ax.set_title("(b) Learned band widths")
    style.tidy(ax)

    # (c) The poles themselves, on the unit disc.
    ax = axes[2]
    circle = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(circle), np.sin(circle), color="0.75", lw=0.8)
    ax.axhline(0, color="0.85", lw=0.6)
    ax.axvline(0, color="0.85", lw=0.6)
    # The poles are read back per band as the radius and angle of every state,
    # rather than reconstructed from the band centre, so a branch that stayed
    # on the real axis is visible as such instead of being drawn where the
    # band says it should have gone.
    first = records[0]["bands"]
    for position, band in enumerate(first.get("poles") or []):
        radii = np.atleast_1d(band.get("radius", []))
        angles = np.atleast_1d(band.get("angle", []))
        for index, (radius, angle) in enumerate(zip(radii, angles)):
            for sign in (1, -1):
                ax.scatter(radius * np.cos(angle), sign * radius * np.sin(angle),
                           s=48, color=style.BAND_COLOURS[position % 4], zorder=3,
                           edgecolor="white", linewidth=0.6,
                           label=f"band {position}" if sign == 1 and index == 0 else None)
    ax.set_aspect("equal")
    ax.set_xlim(-1.15, 1.15)
    ax.set_ylim(-1.15, 1.15)
    ax.set_xlabel("Re")
    ax.set_ylabel("Im")
    ax.set_title(f"(c) Poles inside the unit disc\n({records[0]['dataset']})")
    ax.legend(fontsize=7, loc="lower left")
    ax.grid(False)
    style.tidy(ax)

    fig.tight_layout()
    return style.save(fig, FIG_DIR / "fig7_interpretability.png")


# --------------------------------------------------------------------------
# Figure 8: efficiency and the critical-difference diagram
# --------------------------------------------------------------------------
def _critical_difference(ax, mean_ranks: dict, cd: float, n_cells: int) -> None:
    """Demsar's critical-difference diagram: ranks on a line, cliques joined."""
    items = sorted(mean_ranks.items(), key=lambda kv: kv[1])
    names = [n for n, _ in items]
    ranks = [r for _, r in items]
    low, high = 0.8, len(items) + 0.2

    ax.set_xlim(high, low)   # best rank on the left
    ax.set_ylim(-0.7 * len(items) - 0.45, 1.95)
    ax.axis("off")
    ax.plot([low, high], [0, 0], color="0.2", lw=1.2)
    for tick in range(int(np.ceil(low)), int(np.floor(high)) + 1):
        ax.plot([tick, tick], [0, 0.17], color="0.2", lw=1.0)
        ax.text(tick, 0.34, str(tick), ha="center", fontsize=8)

    for index, (name, rank) in enumerate(items):
        depth = -0.7 * (index + 1)
        side = 1 if index < len(items) / 2 else -1
        edge = low if side > 0 else high
        ax.plot([rank, rank], [0, depth], color="0.45", lw=0.8)
        ax.plot([rank, edge], [depth, depth], color="0.45", lw=0.8)
        ax.text(edge, depth, f" {name} ({rank:.2f}) ",
                ha="right" if side > 0 else "left", va="center", fontsize=8)

    # A clique bar joins models that the post-hoc cannot separate.
    level = 0.55
    for i in range(len(items)):
        j = i
        while j + 1 < len(items) and ranks[j + 1] - ranks[i] <= cd:
            j += 1
        if j > i and not (i > 0 and ranks[j] - ranks[i - 1] <= cd):
            ax.plot([ranks[i], ranks[j]], [level, level], color="#b2182b", lw=3.0,
                    solid_capstyle="round")
            level += 0.3

    ax.plot([low + 0.1, low + 0.1 + cd], [1.55, 1.55], color="0.2", lw=1.6)
    ax.text(low + 0.1 + cd / 2, 1.72, f"CD = {cd:.2f}", ha="center", fontsize=8)
    ax.set_title(f"(c) Critical difference, {n_cells} cells", fontsize=9.5)


def figure8_efficiency(agg: pd.DataFrame) -> str | None:
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    path = ROOT / "results" / "efficiency" / "efficiency.json"
    payload = json.loads(path.read_text()) if path.exists() else {}
    friedman = stats_module.friedman_nemenyi(agg) if not agg.empty else {"error": "no runs"}
    if not payload and "error" in friedman:
        return None

    style.apply()
    # The critical-difference diagram hangs its model names off a rank axis
    # and is unreadable in a third of the page, so it takes the full lower row.
    fig, panels = plt.subplot_mosaic([["a", "b"], ["c", "c"]],
                                     figsize=(style.PAGE_WIDTH, 6.0),
                                     height_ratios=[1.0, 1.25])
    axes = [panels["a"], panels["b"], panels["c"]]

    # (a) Accuracy against cost, where down-and-left is better.
    ax = axes[0]
    costs = {r["model"]: r for r in payload.get("cost_table", [])}
    if costs and not agg.empty:
        table = pivot_metric(agg, "mse_mean")
        points = []
        for model in [m for m in MODEL_ORDER if m in costs and m in table.columns]:
            mean_mse = table[model].mean()
            if not np.isfinite(mean_mse):
                continue
            record = costs[model]
            ax.scatter(record["parameters"], mean_mse, s=90,
                       color=style.PALETTE[model], edgecolor="white", linewidth=0.8,
                       zorder=3, label=MODEL_LABELS[model])
            points.append((record["parameters"], mean_mse, model))
        # Six points over two decades put several names on top of their own
        # markers. Cycling through four placements in order of model size
        # separates them without hand-positioning any single label, which
        # would silently go wrong the next time the numbers change.
        placements = [(0, 11, "center"), (0, -17, "center"),
                      (11, -4, "left"), (-11, -4, "right")]
        for rank, (x, y, model) in enumerate(sorted(points)):
            dx, dy, align = placements[rank % len(placements)]
            ax.annotate(MODEL_LABELS[model].split(" (")[0], (x, y), fontsize=7.2,
                        xytext=(dx, dy), ha=align, zorder=4,
                        textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="white",
                                  edgecolor="none", alpha=0.75))
        ax.margins(x=0.16, y=0.18)
        ax.set_xscale("log")
        # Minor tick labels collide at this width; the decade ticks are enough
        # to read a scatter whose points are already named.
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlabel("trainable parameters")
        ax.set_ylabel("mean MSE over all cells")
        ax.set_title("(a) Accuracy against model size")
    style.tidy(ax)

    # (b) Latency against lookback: the linear-scaling claim.
    ax = axes[1]
    scaling = pd.DataFrame(payload.get("scaling", []))
    if not scaling.empty:
        for model in [m for m in MODEL_ORDER if m in set(scaling["model"])]:
            block = scaling[(scaling["model"] == model)
                            & scaling["inference_ms"].notna()]
            if block.empty:
                continue
            ax.loglog(block["seq_len"], block["inference_ms"], marker="o", ms=4,
                      color=style.PALETTE[model], label=MODEL_LABELS[model],
                      lw=2.0 if model == "famamba" else 1.1,
                      ls="-" if model == "famamba" else "--")
        lengths = np.array(sorted(set(scaling["seq_len"])), dtype=float)
        reference = scaling[scaling["inference_ms"].notna()]
        if len(lengths) > 1 and not reference.empty:
            anchor = float(reference["inference_ms"].min())
            ax.loglog(lengths, anchor * lengths / lengths[0], color="0.6",
                      lw=0.8, ls=":", label=r"$O(L)$ reference")
            ax.loglog(lengths, anchor * (lengths / lengths[0]) ** 2, color="0.6",
                      lw=0.8, ls="-.", label=r"$O(L^2)$ reference")
        ax.set_xlabel("lookback length")
        ax.set_ylabel("inference (ms/batch)")
        ax.set_title("(b) Cost against sequence length")
        ax.legend(fontsize=6.8, ncol=2, columnspacing=0.8,
                  handlelength=1.4, handletextpad=0.4, loc="upper left")
    style.tidy(ax)

    # (c) The critical-difference diagram.
    if "error" not in friedman and friedman.get("critical_difference"):
        _critical_difference(axes[2], friedman["mean_ranks"],
                             friedman["critical_difference"], friedman["n_cells"])
    else:
        axes[2].axis("off")

    fig.tight_layout()
    return style.save(fig, FIG_DIR / "fig8_efficiency.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    frame = load_runs()
    agg = aggregate_seeds(main_runs(frame)) if not frame.empty else pd.DataFrame()

    produced, skipped = [], []
    builders = [
        ("fig1 motivation", lambda: figure1_motivation()),
        ("fig3 architecture", lambda: figure3_architecture()),
        ("fig4 main results", lambda: figure4_main(agg)),
        ("fig5 pbse", lambda: figure5_pbse(agg)),
        ("fig6 qualitative", lambda: figure6_qualitative()),
        ("fig7 interpretability", lambda: figure7_interpretability()),
        ("fig8 efficiency", lambda: figure8_efficiency(agg)),
    ]
    for label, builder in builders:
        result = builder()
        (produced if result else skipped).append(label)

    print(f"\n{len(produced)} figures written, {len(skipped)} skipped for missing inputs")
    for label in skipped:
        print("  skipped:", label)
    print("  figure 2 is produced by analysis/theory.py")


if __name__ == "__main__":
    main()

