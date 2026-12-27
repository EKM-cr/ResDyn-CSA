"""Recompute the archived W64 control using the standard library."""
import argparse
import json
from pathlib import Path
from statistics import mean, stdev


DEFAULT = Path(__file__).resolve().parents[2] / "results" / "shared_kv"
SEEDS = (42, 1337, 2026, 3407, 12345)
CELLS = ("A", "B", "C", "D")


def collect(root):
    runs = {}
    seen = set()
    for seed in SEEDS:
        fingerprints = set()
        for cell in CELLS:
            path = root / f"{cell}_s{seed}_4000_graph.json"
            r = json.loads(path.read_text(encoding="utf-8"))
            expected = dict(seed=seed, data_seed=seed + 1000000, steps=4000, batch_size=32,
                            window_size=64 if cell in "AB" else None, use_shift=cell in "BD",
                            shared_kv=True, inverse_rope_output=True, overlap=False,
                            indexer_overlap=True, exclude_pad_kl=False, graph=True,
                            probe_seed=9999, iso_seed=20260, eval_seed=12345)
            for field, value in expected.items():
                if r[field] != value:
                    raise ValueError(f"{path}: unexpected {field}")
            if r["config"][0] != cell or not r["inv_rope_err"] < 1e-5:
                raise ValueError(f"{path}: incorrect configuration or rotation")
            fingerprints.add((r["common_init_sha256"], r["batches_sha256"]))
            t = r["trajectory"]
            iso = r["iso_distance"]["1000"]
            if any(q["tok_total"] != 38016 or q["n_seqs"] != 768 for q in iso.values()):
                raise ValueError(f"{path}: unexpected paired probe size")
            runs[seed, cell] = dict(
                early_grad=mean(t[str(i)]["comp_kv_grad_sq_share_pct"] for i in (50, 150, 300, 500, 750)),
                far_500=t["500"]["acc"]["lag_gt64"],
                far_1000=t["1000"]["acc"]["lag_gt64"],
                final_exact=r["final_800"]["exact_str"],
                final_far=r["final_800"]["lag_gt64"],
                lag64=iso["64"]["tok"], lag68=iso["68"]["tok"],
                gap=iso["68"]["tok"] - iso["64"]["tok"],
            )
        if len(fingerprints) != 1 or seen.intersection(fingerprints):
            raise ValueError(f"Pairing check failed for seed {seed}")
        seen.update(fingerprints)
    return runs


def summarize(runs):
    out = {}
    for field in runs[SEEDS[0], "A"]:
        series = {k: [runs[s, k][field] for s in SEEDS] for k in CELLS}
        for left, right in ("DB", "CA", "BA", "DC"):
            series[left+"-"+right] = [a-b for a, b in zip(series[left], series[right])]
        series["interaction"] = [a-b for a, b in zip(series["D-B"], series["C-A"])]
        out[field] = {k: {"mean": round(mean(v), 6), "sd": round(stdev(v), 6),
                          "values": [round(x, 6) for x in v]} for k, v in series.items()}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=DEFAULT)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    results = summarize(collect(args.directory))
    if args.json:
        print(json.dumps({"seeds": SEEDS, "metrics": results}, indent=2, allow_nan=False))
    else:
        print("Five paired seeds. Mean +/- sample SD. Cells in %, contrasts in pp.")
        for field, series in results.items():
            print(field, "  ".join(f"{k} {x['mean']:.2f} +/- {x['sd']:.2f}" for k, x in series.items()))
