"""Audit the released logs, source data, polynomial bounds and article statistics.

Runs with the Python standard library alone. No training and no files written.
"""
from pathlib import Path
from statistics import mean
from math import log, sqrt
import csv
import hashlib
import json

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "results"
FAMILY = DATA / "family"
WIDTHS = DATA / "widths"
THEORY = DATA / "theory"


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def check(condition, what):
    if not condition:
        raise ValueError(what)


def logs(directory, method, seed):
    path = directory / f"{method}_{seed}.csv"
    r = rows(path)
    check([int(x["step"]) for x in r] == list(range(0, 601, 30)), path)
    check(all(int(x["seed"]) == seed and int(x["tokens"]) == 1024 * int(x["step"]) for x in r), path)
    return r


def polynomial():
    def p(x):
        return 3.4445 * x - 4.7750 * x**3 + 2.0315 * x**5

    def derivative(x):
        return 3.4445 - 14.325 * x**2 + 10.1575 * x**4

    for l, u, low, high in [(.55452, .55453, 1.2023, 1.2025),
                             (1.05013, 1.05014, .6816, .6820)]:
        check(derivative(l) * derivative(u) < 0, "Derivative bracket")
        check(low < 3.4445*l - 4.7750*u**3 + 2.0315*l**5, "Extremum lower bound")
        check(3.4445*u - 4.7750*l**3 + 2.0315*u**5 < high, "Extremum upper bound")
    check(.9778 < p(1.21) < .9779, "Endpoint")
    x, y = [s/(sqrt(10001)+1e-7) for s in (100, 1)]
    for j in range(6):
        print(f"Diagonal example, k={j}: {x:.4f}, {y:.4f}")
        x, y = p(x), p(y)


def convergence():
    for name, count in [("deterministic", 3), ("stochastic", 24)]:
        r = rows(THEORY / (name+".csv"))
        budgets = sorted({int(x["T"]) for x in r})
        check(len(budgets) == 6, "Missing budgets")
        for value, limit in [("exact_nuc", "exact_bound"), ("ns5_f", "ns5_bound")]:
            xs, ys = [], []
            for t in budgets:
                sample = [x for x in r if int(x["T"]) == t]
                check(len(sample) == count == len({x["seed"] for x in sample}), "Unpaired seeds")
                observed = mean(float(x[value]) for x in sample)
                bound = mean(float(x[limit]) for x in sample)
                # The stochastic expectation bound does not constrain individual runs.
                # This check describes the released sample means only.
                check(observed <= bound, f"{name} sample mean above bound at {t}")
                xs.append(log(t))
                ys.append(log(observed))
            slope = sum((x-mean(xs))*(y-mean(ys)) for x,y in zip(xs,ys))/sum((x-mean(xs))**2 for x in xs)
            print(f"{name} {value} log-log slope: {slope:.5f}")


def language_model():
    config = json.loads((FAMILY/"config.json").read_text(encoding="utf-8"))
    widths = json.loads((WIDTHS/"config.json").read_text(encoding="utf-8"))
    depth = json.loads((DATA/"controlled"/"config.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((ROOT/"data"/"tinyshakespeare.txt").read_bytes()).hexdigest()
    check(config["data"]["sha256"] == digest == depth["data"]["sha256"], "Corpus SHA-256")
    check(config["data"]["report_starts_sha256"] == widths["report"] ==
          depth["data"]["report_starts_sha256"], "Report split")
    check(widths["seeds"] == config["seeds"] == depth["seeds"], "Seeds")
    hits = [0, 0]
    late = [0, 0]
    endpoints = {key: [] for key in ("JJ","JL","LJ","LL")}
    for seed in config["seeds"]:
        ref = {k: logs(FAMILY,k,seed) for k in ("Muon","equal_shrink","KimiBase","MuonClip")}
        for key in endpoints:
            r = logs(WIDTHS, key, seed)
            endpoints[key].append(float(r[-1]["ce"]))
            if key in ("JJ","LL"):
                baseline = ref["Muon" if key == "JJ" else "equal_shrink"]
                gap = max(abs(float(a["ce"])-float(b["ce"])) for a,b in zip(r,baseline))
                check(gap < 1e-6, f"{key} replay, seed={seed}, gap={gap}")
        check(all(a["ce"]==b["ce"] for a,b in zip(ref["MuonClip"],ref["KimiBase"])), "Inactive clipping")
        check(int(ref["MuonClip"][-1]["over_threshold"]) == 0, "Unexpected normal-rate trigger")
        for i,method in enumerate(("KimiBase","MuonClip")):
            r = logs(FAMILY, "stress_"+method, seed)
            check(int(r[-1]["head_steps"]) == 4800 and int(r[2]["over_threshold"]) == 0, "Monitoring")
            hits[i] += int(r[-1]["over_threshold"])
            late[i] += int(r[-1]["over_threshold"])-int(r[-2]["over_threshold"])
            if i==0:
                check(all(int(b["over_threshold"])-int(a["over_threshold"])==240
                          for a,b in zip(r[4:],r[5:])), "Stress windows")
    print("QK crossings off/on, total and last 30 steps:", hits, late)
    for key, vals in endpoints.items():
        print(f"{key} mean CE: {mean(vals):.6f}")
    print("Width interaction:", mean(endpoints["LL"])-mean(endpoints["LJ"])
          -mean(endpoints["JL"])+mean(endpoints["JJ"]))


if __name__ == "__main__":
    polynomial()
    convergence()
    language_model()
    print("Checks passed.")
