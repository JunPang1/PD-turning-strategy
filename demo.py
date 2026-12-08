"""Run CMSL-Turn inference and redraw Fig. 3B trajectories by joint."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
import numpy as np
import torch

from cmsl_turn.inference import FrozenModel

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ASSETS = Path(__file__).resolve().parent / "assets"
JOINTS = ("pelvis", "hip", "knee", "ankle")
LIMB_LABELS = {"support": "Support limb", "stepping": "Stepping limb"}


def trajectory_figure(data, channel_table, joint):
    time = data["time_pct"]
    means = data["mean"]
    sems = data["sem"]
    states = data["state_names"]
    colors = data["state_colors"]
    toeoff = data["median_toeoff_pct"].item()
    unit = {"degree": "°"}[data["angle_unit"].item()]
    channels = [channel_table[channel_id] for channel_id in data["channel_ids"]]
    panels = [(index, channel) for index, channel in enumerate(channels) if channel["joint"] == joint]
    nrows = 2 if joint in ("hip", "ankle") else 1
    ncols = len(panels) // nrows
    height = 5.7 if nrows == 2 else 3.35
    top_margin = 0.32 if joint == "pelvis" else 0.65

    with plt.rc_context({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.15 * ncols + 0.65, height), squeeze=False)
        fig.subplots_adjust(
            left=0.099, right=0.975, top=1 - top_margin / height,
            bottom=0.91 / height, hspace=0.63, wspace=0.34,
        )
        for ax, (index, channel) in zip(axes.flat, panels, strict=True):
            for state, label in enumerate(states):
                mean = means[state, :, index]
                sem = sems[state, :, index]
                ax.plot(time, mean, color=colors[state], lw=1.4, label=label)
                ax.fill_between(time, mean - sem, mean + sem, color=colors[state], alpha=0.10, linewidth=0)
            ax.axvline(toeoff, color="#A8A8A8", lw=0.8, linestyle="--", label="Median toe-off", zorder=1)
            title = f"{channel['joint'].capitalize()}.{channel['motion'].capitalize()}"
            ax.set_title(title, loc="left", fontsize=10, weight="bold")
            ax.set(xlim=(0, 100), xticks=(0, 50, 100))
            ax.tick_params(labelsize=9, length=3, width=0.75)

        if joint != "pelvis":
            limb_axes = axes.T if joint == "knee" else axes
            for group, (_, channel) in zip(limb_axes, panels[::limb_axes.shape[1]], strict=True):
                first = group[0].get_position()
                last = group[-1].get_position()
                fig.text(
                    (first.x0 + last.x1) / 2, first.y1 + 0.34 / height,
                    LIMB_LABELS[channel["block"]], ha="center", va="bottom", fontsize=11, weight="bold",
                )

        for ax in axes[:, 0]:
            ax.set_ylabel(f"Joint angle ({unit})", fontsize=11)
        fig.align_ylabels(axes[:, 0])
        for ax in axes[-1]:
            ax.set_xlabel("Step (%)", fontsize=11)
        fig.legend(
            handles=axes[0, 0].lines, loc="lower center", bbox_to_anchor=(0.5, 0.11 / height),
            borderaxespad=0, ncol=6, fontsize=9, frameon=False,
        )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("demo_outputs"))
    args = parser.parse_args()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = FrozenModel(ASSETS / "model.pt")
    with np.load(ASSETS / "examples.npz", allow_pickle=False) as examples:
        results = model.predict(examples["X"], examples["toeoff_idx"])
        ids = examples["example_id"]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions = args.output_dir / "predictions.csv"
    rows = [
        (example, int(local), state, f"{rmse:.8f}")
        for example, local, state, rmse in zip(
            ids, results["local_state"], results["consensus_state"], results["recon_rmse_deg"], strict=True
        )
    ]
    header = ("example_id", "local_state", "consensus_state", "recon_rmse_deg")
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

    with (ASSETS / "joint_channels.csv").open(newline="", encoding="utf-8") as stream:
        channel_table = {row["channel_id"]: row for row in csv.DictReader(stream)}
    with np.load(ASSETS / "fig3_trajectories.npz", allow_pickle=False) as summary:
        for joint in JOINTS:
            fig = trajectory_figure(summary, channel_table, joint)
            fig.savefig(args.output_dir / f"consensus_{joint}.png", dpi=300, facecolor="white")
            plt.close(fig)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    print(f"Saved {predictions} and {len(JOINTS)} trajectory figures in {args.output_dir}")


if __name__ == "__main__":
    main()
