"""Run the hourly building load backtest from the repository root."""

import argparse
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from src.backtest import evaluate
from src.data_processing import load_or_generate_dataset


def plot_week(predictions, path, source):
    week = predictions.iloc[:168]
    name = week.columns[-1]
    with plt.rc_context(
        {"svg.fonttype": "none", "svg.hashsalt": "power", "font.size": 11}
    ):
        fig, ax = plt.subplots(figsize=(11, 3.8))
        fig.subplots_adjust(left=0.07, right=0.975, top=0.74, bottom=0.16)
        fig.text(
            0.07,
            0.88,
            "Hourly electricity demand",
            size=19,
            weight="bold",
            color="#152d46",
        )
        fig.text(
            0.07,
            0.79,
            f"{source}  /  First {len(week)} hours of the holdout  /  One hour ahead",
            color="#475569",
        )
        ax.plot(week.index, week.Actual, color="#263d66", label="Observed", lw=1.6)
        ax.plot(week.index, week[name], color="#c54f22", label=name, lw=1.6)
        ax.set_ylabel("Power (kW)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
        ax.grid(axis="y", color="#dce4ed")
        ax.spines[:].set_visible(False)
        ax.legend(loc="lower right", bbox_to_anchor=(1, 1.04), ncol=2, frameon=False)
        ax.margins(x=0.005)
        fig.savefig(path, metadata={"Date": None})
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stack", action="store_true", help="Use the optional XGBoost-based ensemble"
    )
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    source = "Meter data" if Path("ENERGYDATA.xlsx").is_file() else "Simulation"
    predictions, scores = evaluate(load_or_generate_dataset(), args.stack)
    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out / "predictions.csv", index_label="hour")
    scores.to_csv(args.out / "scores.csv", index_label="method")
    plot_week(predictions, args.out / "week.svg", source)
    print(f"{source} | {len(predictions)} hourly predictions")
    print(scores.round(3).to_string())


if __name__ == "__main__":
    main()
