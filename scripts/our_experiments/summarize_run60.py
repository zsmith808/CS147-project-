import argparse
import ast
import glob
import os
import re

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

MODELS = {
    "bi-GRU": "bigru_h360_60",
    "TDS baseline": "tds_60",
    "CNN+GRU": "convgru_60",
    "GRU": "gru_h616_60",
    "LSTM": "lstm_h520_60",
    "Transformer": "transformer_60",
}
COLORS = ["#1f77b4", "#9467bd", "#ff7f0e", "#2ca02c", "#d62728", "#8c564b"]
LINESTYLES = ["-", "--", "-", "-", "-", "-"]
STEPS_PER_EPOCH = 120
NUM_EPOCHS = 60
METRICS = ["CER", "SER", "IER", "DER"]


def parse_console_log(path):
    with open(path, errors="ignore") as handle:
        text = handle.read()
    final = ast.literal_eval(text[text.rindex("{'val_metrics'"):].strip())
    checkpoint = final["best_checkpoint"]
    run = re.search(r"logs/(\d{4}-\d{2}-\d{2}/\d{2}-\d{2}-\d{2})/", checkpoint).group(1)
    epoch = int(re.search(r"epoch=(\d+)", checkpoint).group(1))
    return final["val_metrics"][0], final["test_metrics"][0], run, epoch


def read_scalars(run_dir):
    scalars = {}
    pattern = os.path.join(run_dir, "lightning_logs", "version_0", "events*")
    for path in sorted(glob.glob(pattern)):
        accumulator = EventAccumulator(path, size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags()["scalars"]:
            for event in accumulator.Scalars(tag):
                scalars.setdefault(tag, {})[event.step] = event.value
    return scalars


def build_curves(model, scalars):
    rows = []
    for epoch in range(NUM_EPOCHS):
        first_step = STEPS_PER_EPOCH * epoch
        last_step = STEPS_PER_EPOCH * (epoch + 1) - 1
        in_epoch = [
            value
            for step, value in scalars["train/loss"].items()
            if first_step <= step <= last_step
        ]
        rows.append(
            {
                "model": model,
                "epoch": epoch,
                "val_cer": scalars["val/CER"][last_step],
                "val_loss": scalars["val/loss"][last_step],
                "train_loss": sum(in_epoch) / len(in_epoch),
            }
        )
    return rows


def plot_curves(curves, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for model, color, linestyle in zip(MODELS, COLORS, LINESTYLES):
        run = curves[curves.model == model]
        axes[0].plot(run.epoch, run.val_cer, linestyle, color=color, lw=1.4, label=model)
        after_first = run[run.epoch >= 1]
        axes[1].plot(after_first.epoch, after_first.val_loss, linestyle, color=color, lw=1.4)
    axes[0].set_ylim(15, 80)
    axes[0].set_ylabel("validation CER (%)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.6, 0.8, 1, 2, 3])
    axes[1].set_yticklabels(["0.6", "0.8", "1", "2", "3"])
    axes[1].minorticks_off()
    axes[1].set_ylabel("validation loss (log scale)")
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.set_xlim(0, NUM_EPOCHS)
        axis.set_xticks(range(0, NUM_EPOCHS + 1, 10))
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(9)
        axis.yaxis.label.set_size(9)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="logs")
    parser.add_argument("--console", default="logs/console60")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    table, curve_rows = [], []
    for model, name in MODELS.items():
        val, test, run, epoch = parse_console_log(os.path.join(args.console, name + ".log"))
        row = {"model": model, "best_epoch": epoch}
        for metric in METRICS:
            row["val_" + metric.lower()] = round(val["val/" + metric], 2)
        for metric in METRICS:
            row["test_" + metric.lower()] = round(test["test/" + metric], 2)
        table.append(row)
        curve_rows += build_curves(model, read_scalars(os.path.join(args.runs, run)))

    curves = pd.DataFrame(curve_rows)
    pd.DataFrame(table).to_csv(os.path.join(args.out, "results60.csv"), index=False)
    curves.to_csv(os.path.join(args.out, "curves60.csv"), index=False)
    plot_curves(curves, os.path.join(args.out, "curves60.png"))


if __name__ == "__main__":
    main()
