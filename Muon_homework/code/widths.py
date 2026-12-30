"""Two-by-two intervention on the two input widths, matching decay step by step."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
SEEDS = (107, 229, 383)
OUT = ROOT / "results" / "widths"
FAMILY = ROOT / "results" / "family"
CASES = ("JJ", "JL", "LJ", "LL")


def make_groups(hidden, *, case, settings):
    """Position 0 controls n=128 matrices and position 1 controls n=512."""
    by_width = {128: [], 512: []}
    for p in hidden:
        by_width[p.shape[1]].append(p)
    assert [len(p) for p in by_width.values()] == [6, 2]
    return [dict(params=by_width[width], **settings[mode])
            for width, mode in zip((128, 512), case)]


def experiment():
    import torch
    from controlled import run, split_data, write_csv

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, _, report, meta = split_data()
    cfg = json.loads((FAMILY / "config.json").read_text())
    selected = cfg["chosen"]
    rate_j, rate_l = selected["Muon"], selected["Moonlight"]
    wd = cfg["decay_hidden"]
    settings = {
        "J": dict(recipe="Muon", lr=rate_j, weight_decay=wd),
        "L": dict(recipe="Moonlight", lr=rate_l, weight_decay=wd * rate_j / rate_l)
    }
    OUT.mkdir(exist_ok=True, parents=True)
    recorded = dict(torch=str(torch.__version__), settings=settings, seeds=SEEDS,
                    widths=[128, 512], cases=CASES, report=meta["report_starts_sha256"])
    (OUT / "config.json").write_text(json.dumps(recorded, indent=2) + "\n")
    for i, seed in enumerate(SEEDS):
        for case in CASES[i:]+CASES[:i]:
            groups = partial(make_groups, case=case, settings=settings)
            rows = run(case, rate_j, seed, train, report, len(meta["vocab"]),
                       recipe="Muon", hidden_groups=groups)
            for row in rows:
                del row["lr"]
                for width, mode in zip((128, 512), case):
                    row[f"lr_{width}"] = settings[mode]["lr"]
                    row[f"decay_{width}"] = settings[mode]["weight_decay"]
            write_csv(OUT / f"{case}_{seed}.csv", rows)
            print(seed, case, rows[-1]["ce"], flush=True)


def curve(path):
    with path.open() as source:
        return [float(row["ce"]) for row in csv.DictReader(source)]


def summarize():
    scores = {}
    for case in CASES:
        scores[case] = []
        for seed in SEEDS:
            points = curve(OUT / f"{case}_{seed}.csv")
            assert len(points) == 21
            if case in ("JJ", "LL"):
                name = "Muon" if case == "JJ" else "equal_shrink"
                previous = curve(FAMILY / f"{name}_{seed}.csv")
                gap = max(abs(x-y) for x, y in zip(points, previous))
                print("Reference replay", seed, case, "maximum CE difference", gap)
            scores[case].append(points[-1])
    rows = []
    for case in CASES:
        values = scores[case]
        row = [case[0], case[1]]+[f"{v:.4f}" for v in values]
        row += [f"{mean(values):.4f}", f"{stdev(values):.4f}"]
        rows.append(" & ".join(row) + r" \\")
    out = ROOT.parent / "paper" / "tables"
    out.mkdir(exist_ok=True, parents=True)
    (out / "widths.tex").write_text("\n".join(rows) + "\n")
    for a,b in (("JL","JJ"),("LL","LJ"),("LJ","JJ"),("LL","JL")):
        delta = [x-y for x,y in zip(scores[a],scores[b])]
        print(a, "minus", b, mean(delta), delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true")
    if not parser.parse_args().plot_only:
        experiment()
    summarize()

