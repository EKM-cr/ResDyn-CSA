"""Verify the nine paired window runs and reproduce Appendix B from counts."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[2] / "results" / "mqar_window"
SEEDS = (42, 123, 2026)
WINDOWS = (0, 32, 64)
STEPS = range(0, 6001, 250)


def check_counts(row, totals):
    return (
        row.keys() == totals.keys()
        and all(isinstance(n, int) and 0 <= n <= totals[k] for k, n in row.items())
        and row["far"] == row["b265_508"] + row["b509_952"]
        == row["far_duplicate"] + row["far_unique"] == row["far_cross"] + row["far_aligned"]
        and row["all"] == row["b121_264"] + row["far"]
        == row["aligned"] + row["cross"] == row["duplicate"] + row["unique"]
    )


def read(directory):
    runs = {}
    for s in SEEDS:
        for w in WINDOWS:
            path = directory / f"w{w}_{s}.json"
            r = runs[s, w] = json.loads(path.read_bytes())
            ref = runs[42, 0]
            if (r["seed"], r["width"], r["steps"], r["params"]) != (s, w, 6000, 730320):
                raise ValueError(f"Unexpected configuration in {path}")
            for k in ("train", "test", "counts", "torch", "embedding_std"):
                if r[k] != ref[k]:
                    raise ValueError(f"Mismatch in {path} for {k}")
            if r["initial"] != runs[s, 0]["initial"] or r["local_indices"] != runs[42, w]["local_indices"]:
                raise ValueError(f"Initialization or local mask mismatch in {path}")
            if set(r["snap"]) != set(map(str, STEPS)):
                raise ValueError(f"Incomplete checkpoint schedule in {path}")
            counts = r["counts"]
            if not check_counts(counts, counts) or (counts["all"], counts["b265_508"], counts["b509_952"]) != (5760, 1844, 3085):
                raise ValueError(f"Unexpected probe denominators in {path}")
            for t, snap in r["snap"].items():
                if not check_counts(snap["correct"], counts):
                    raise ValueError(f"Inconsistent counts in {path} at step {t}")
    if len({r["initial"] for r in runs.values()}) != len(SEEDS):
        raise ValueError("Repeated initialization across seeds")
    if len({r["local_indices"] for r in runs.values()}) != len(WINDOWS):
        raise ValueError("Repeated local index mask across widths")
    return runs


def curve(run, subset):
    return [100 * run["snap"][str(t)]["correct"][subset] / run["counts"][subset] for t in STEPS]


def integrated(y):
    # Trapezoidal integral divided by the 6,000-update interval.
    return sum((a + b) / 2 for a, b in zip(y, y[1:])) / (len(y) - 1)


def report(runs, subset):
    scores = {}
    print(f"\n{subset} (n={runs[42, 0]['counts'][subset]})")
    print("seed       W0     W32     W64   W0-W32  W0-W64  (integrated accuracy)")
    for s in SEEDS:
        for w in WINDOWS:
            y = curve(runs[s, w], subset)
            scores[s, w] = [integrated(y)] + [y[STEPS.index(t)] for t in (2000, 3000, 6000)]
        a, b, c = (scores[s, w][0] for w in WINDOWS)
        print(f"{s:4}   {a:6.2f}  {b:6.2f}  {c:6.2f}  {a-b:+7.2f} {a-c:+7.2f}")
    print("access        integrated            2000            3000            6000  (mean +/- sample SD)")
    for w, paired in [(0, False), (32, False), (64, False), (32, True), (64, True)]:
        label = f"W0-W{w}" if paired else f"W{w}"
        rows = [scores[s, w] for s in SEEDS]
        if paired:
            rows = [[a-b for a, b in zip(scores[s, 0], row)] for s, row in zip(SEEDS, rows)]
        print(f"{label:8}" + "".join(f"{mean(v):7.2f} +/-{stdev(v):5.2f}" for v in zip(*rows)))


def plot(runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.25), sharey=True)
    fig.subplots_adjust(left=.092, right=.978, top=.74, bottom=.21, wspace=.18)
    for ax, seed in zip(axes, SEEDS):
        for w, color, marker in zip(WINDOWS, ("#00786d", "#38589b", "#bf5c1e"), "os^"):
            ax.plot(STEPS, curve(runs[seed, w], "far"), color=color, marker=marker,
                    markersize=3.2, linewidth=1.5, label=f"W{w}", markeredgewidth=0.3,
                    markeredgecolor="white")
        ax.set_title(f"Seed {seed}", fontsize=10, loc="left", weight="bold", color="#172e42")
        ax.set(xlim=(-60, 3060), ylim=(-4, 105), yticks=range(0, 101, 25),
               xticks=[0, 1000, 2000, 3000], xticklabels=["0", "1k", "2k", "3k"])
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=3)
        ax.grid(axis="y", color="#d9e0e5", linewidth=.65)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False)
    fig.text(.53, .015, "Training updates", ha="center")
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=ROOT)
    parser.add_argument("--all-subsets", action="store_true", help="Also print lag, alignment and key-collision breakdowns")
    parser.add_argument("--plot", type=Path, help="Write the first 3,000 updates as a figure (requires Matplotlib)")
    args = parser.parse_args()
    runs = read(args.directory)
    for subset in (runs[42, 0]["counts"] if args.all_subsets else ("far", "b121_264", "all")):
        report(runs, subset)
    if args.plot:
        plot(runs, args.plot)
