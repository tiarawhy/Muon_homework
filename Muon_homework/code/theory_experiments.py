"""Numerical checks for the Muon bounds and matched inner-loop comparisons.

Run with --plot-only to regenerate the two figures and three tables from CSV.
All training is on CPU in FP64 with one PyTorch thread (see run_matrix.py).
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

from controlled_figures import plt, read, save, setup

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "code/results/theory"
TABLES = ROOT / "paper/tables"
SEEDS = (17, 29, 43)
BUDGETS = (50, 100, 200, 400, 800, 1600)
NOISE_SEEDS = tuple(range(9000, 9024))
STOCHASTIC_BUDGETS = (100, 200, 400, 800, 1600, 3200)
ALPHA, RADIUS, EPSILON = .68, 1.21, 1e-7
DEPTHS = (1, 3, 5, 8, None)
PATH_START = (-2.6, 1.25)
PATH_STEPS, PATH_LR = 60, .12
COLORS = {"GD":"#7F7F7F", "AdamW":"#0072B2", "Polar":"#009E73", "Muon-NS5":"#D55E00"}


def record(name, rows):
    path = OUT / f"{name}.csv"
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def cosine(step, budget):
    return .05 + .95 * .5 * (1 + math.cos(math.pi * step / budget))


def deterministic():
    rows = []
    for seed in SEEDS:
        a, y, origin = problem(seed, 10)
        rank = min(origin.shape)
        delta, _ = value_grad(a, y, origin)
        for budget in BUDGETS:
            eta = math.sqrt(2 * delta / (rank * budget))
            exact, approx = origin.clone(), origin.clone()
            nuclear_sum = exact_sum = approx_sum = 0.
            for _ in range(budget):
                f, h = value_grad(a, y, exact)
                g, j = value_grad(a, y, approx)
                nuclear = float(torch.linalg.svdvals(h).sum())
                nuclear_sum += nuclear
                exact_sum += float(h.norm())
                approx_sum += float(j.norm())
                exact -= eta * polar(h)
                approx -= eta * ns_quintic(j)
                f_next, _ = value_grad(a, y, exact)
                g_next, _ = value_grad(a, y, approx)
                assert f_next <= f - eta * nuclear + .5 * rank * eta**2 + 1e-10
                rhs = g - eta * ALPHA * (float(j.norm()) - EPSILON)
                assert g_next <= rhs + .5 * rank * RADIUS**2 * eta**2 + 1e-10
            exact_bound = delta / (eta * budget) + .5 * rank * eta
            ns_bound = (delta / (eta * budget) + .5 * rank * RADIUS**2 * eta) / ALPHA + EPSILON
            assert nuclear_sum / budget <= exact_bound + 1e-10
            assert approx_sum / budget <= ns_bound + 1e-10
            rows.append(dict(seed=seed, T=budget, eta=eta, delta=delta,
                             exact_nuc=nuclear_sum / budget, exact_bound=exact_bound,
                             exact_f=exact_sum / budget, ns5_f=approx_sum / budget, ns5_bound=ns_bound))
    record("deterministic", rows)


def stochastic_problem():
    # This is the model and target used in noise_experiment.py.
    rng = np.random.default_rng(842)
    u, _ = np.linalg.qr(rng.normal(size=(18, 12)))
    v, _ = np.linalg.qr(rng.normal(size=(12, 12)))
    a = (u * np.geomspace(1, .1, 12)) @ v.T
    target = rng.normal(size=(12, 6))
    return torch.from_numpy(a.T @ a), torch.from_numpy(target)


def stochastic():
    hessian, target = stochastic_problem()
    rank = min(target.shape)
    sigma = .5
    initial = -(hessian @ target)
    delta = -.5 * float((initial * target).sum())
    radius = RADIUS * math.sqrt(rank)
    full_radius = radius + ALPHA / 2
    # Use common noise prefixes between budgets, with paired draws for the two methods.
    shape = (max(STOCHASTIC_BUDGETS), *target.shape)
    noise = np.stack([np.random.default_rng(s).normal(size=shape) for s in NOISE_SEEDS], axis=1)
    draws = torch.from_numpy(noise) * (sigma / math.sqrt(target.numel()))
    exact_direction = torch.vmap(polar)
    approximate_direction = torch.vmap(ns_quintic)
    rows = []
    for budget in STOCHASTIC_BUDGETS:
        eta = budget ** (-.75)
        q = budget ** (-.5)
        beta = 1 - q
        wd = ALPHA / (2 * eta * budget * radius)
        epsilon = EPSILON / budget ** .25
        assert 0 <= eta * wd <= 1
        assert wd * (eta * budget * radius) <= ALPHA / 2 + 1e-12
        exact = torch.zeros_like(draws[0])
        approx = torch.zeros_like(exact)
        approx_m = torch.zeros_like(exact)
        exact_sum = torch.zeros(len(NOISE_SEEDS))
        ns_sum = torch.zeros_like(exact_sum)
        for t in range(budget):
            h_exact = hessian @ (exact - target)
            h_ns = hessian @ (approx - target)
            exact_sum += torch.linalg.svdvals(h_exact).sum(dim=-1)
            ns_sum += torch.linalg.matrix_norm(h_ns)
            g = h_exact + draws[t]
            exact_m = g if t == 0 else beta * exact_m + q * g
            approx_m = beta * approx_m + q * (h_ns + draws[t])
            exact -= eta * exact_direction(exact_m)
            # ns_quintic(x) divides x by ||x|| + 1e-7. Multiplying its input by
            # T^(1/4) gives exactly the requested denominator ||M|| + 1e-7 T^(-1/4).
            d = approximate_direction(approx_m * budget ** .25)
            approx = (1 - eta * wd) * approx - eta * d
        exact_bound = (delta / (eta * budget) + rank * eta * (.5 + 2 * beta / q)
                       + 2 * math.sqrt(rank) * sigma * (math.sqrt(q / (1 + beta)) + 1 / (budget * q)))
        tracking = float(initial.norm()) / (budget * q) + sigma * math.sqrt(q / (1 + beta))
        tracking += eta * full_radius / q
        ns_bound = (delta / (eta * budget) + (ALPHA + radius) * tracking
                    + ALPHA * epsilon + .5 * eta * full_radius**2) * 2 / ALPHA
        for index, seed in enumerate(NOISE_SEEDS):
            rows.append(dict(seed=seed, T=budget, eta=eta, beta=beta, sigma=sigma,
                             delta=delta, ns5_lambda=wd, ns5_epsilon=epsilon,
                             exact_nuc=float(exact_sum[index]) / budget, exact_bound=exact_bound,
                             ns5_f=float(ns_sum[index]) / budget, ns5_bound=ns_bound))
        print("Stochastic budget", budget, "complete", flush=True)
    record("stochastic", rows)


def inner_depth():
    rows = []
    for seed in SEEDS:
        a, y, origin = problem(seed, 100)
        for k in DEPTHS:
            w, momentum = origin.clone(), torch.zeros_like(origin)
            method = f"NS{k}" if k else "Exact"
            for t in range(801):
                loss, gradient = value_grad(a, y, w)
                if t % 20 == 0:
                    rows.append(dict(seed=seed, method=method, step=t, loss=loss))
                if t == 800:
                    break
                momentum = .95 * momentum + .05 * gradient
                direction = ns_quintic(momentum, k) if k else polar(momentum)
                w -= .01 * cosine(t, 800) * direction
    record("inner_depth", rows)


def path_hessian():
    angle = math.pi / 6
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]])
    return rotation @ np.diag([1., 12.]) @ rotation.T


def paths():
    hessian = torch.from_numpy(path_hessian())
    rows = []
    for method in COLORS:
        xy = torch.tensor(PATH_START)
        m = torch.zeros_like(xy)
        v = torch.zeros_like(xy)
        for t in range(PATH_STEPS + 1):
            g = hessian @ xy
            rows.append(dict(method=method, step=t, x=float(xy[0]), y=float(xy[1]),
                             loss=float(xy @ g) / 2))
            if t == PATH_STEPS:
                break
            if method == "GD":
                direction = g
            elif method == "AdamW":
                m = .9 * m + .1 * g
                v = .95 * v + .05 * g.square()
                direction = (m / (1 - .9**(t + 1))) / (torch.sqrt(v / (1 - .95**(t + 1))) + 1e-8)
            elif method == "Polar":
                direction = polar(torch.diag(g)).diagonal()
            else:
                m = .95 * m + .05 * g
                direction = ns_quintic(torch.diag(m)).diagonal()
            xy -= PATH_LR * cosine(t, PATH_STEPS) * direction
    record("paths", rows)


def table(name, header, rows):
    align = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{tabular}{@{}" + align + r"@{}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    lines.extend(" & ".join(row) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / f"{name}.tex").write_text("\n".join(lines) + "\n")


def mean_and_sd(records, field):
    values = np.array([float(row[field]) for row in records])
    return values.mean(), values.std(ddof=1)


def format_bounds():
    raw = read(OUT / "deterministic.csv")
    rows = []
    for t in BUDGETS:
        batch = [r for r in raw if int(r["T"]) == t]
        assert len(batch) == len(SEEDS)
        fields = ["exact_nuc", "exact_bound", "exact_f", "ns5_f", "ns5_bound"]
        rows.append([str(t)] + [f"{mean_and_sd(batch, f)[0]:.4f}" for f in fields])
    table("deterministic_bounds",
          ["$T$", "精确核范数", "核范数上界", "精确 F 范数", "NS5 F 范数", "NS5 上界"], rows)
    raw = read(OUT / "inner_depth.csv")
    rows = []
    methods = ["NS1", "NS3", "NS5", "NS8", "Exact"]
    for seed in SEEDS:
        ends = {r["method"]: float(r["loss"]) for r in raw
                if int(r["step"]) == 800 and int(r["seed"]) == seed}
        rows.append([str(seed)] + [f"{ends[m]*1e7:.3f}" for m in methods])
    means = [np.mean([float(r["loss"]) for r in raw if r["method"] == m and int(r["step"]) == 800])
             for m in methods]
    rows.append(["均值"] + [f"{value*1e7:.3f}" for value in means])
    table("inner_depth", ["种子", "NS1", "NS3", "NS5", "NS8", "精确极因子"], rows)


def plot_stochastic(label):
    raw = read(OUT / "stochastic.csv")
    budgets = np.array(STOCHASTIC_BUDGETS)
    series = []
    for t in budgets:
        batch = [r for r in raw if int(r["T"]) == t]
        assert len(batch) == len(NOISE_SEEDS)
        fields = ["exact_nuc", "exact_bound", "ns5_f", "ns5_bound"]
        series.append([mean_and_sd(batch, f) for f in fields])
    summary = np.array(series)
    rows = [[str(t)] + [f"{v:.4f}" for v in summary[i, :, 0]] for i, t in enumerate(budgets)]
    table("stochastic_bounds", ["$T$", "精确核范数", "核范数上界", "NS5 F 范数", "NS5 上界"], rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.73), layout="constrained")
    titles = [label("精确极因子", "Exact polar"), label("NS5 与解耦衰减", "NS5 with decay")]
    labels = [label("平均梯度核范数", "Mean nuclear norm"),
              label("平均梯度 F 范数", "Mean Frobenius norm")]
    for j, ax in enumerate(axes):
        observed, sd = summary[:, 2*j, :].T
        upper = summary[:, 2*j+1, 0]
        slope = np.polyfit(np.log(budgets), np.log(observed), deg=1)[0]
        print(f"{titles[j]}: empirical log-log slope {slope:.5f}")
        ax.loglog(budgets, upper, color="#D55E00", lw=1.7, ls="--", marker="s", ms=4.0,
                  label=label("理论上界", "Upper bound"))
        ax.errorbar(budgets, observed, yerr=sd, color="#0072B2", marker="o", ms=4.2,
                    lw=1.8, capsize=2.8, label=label("实测均值", "Observed"))
        ax.set(xticks=budgets, xticklabels=[str(t) for t in budgets], title=titles[j],
               xlabel=label("迭代预算 T", "Iteration budget T"), ylabel=labels[j])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_xlim(82, 3900)
        ax.set_ylim(observed.min() * .7, upper.max() * 1.4)
        ticks = [1.5, 2, 3, 4, 6, 8, 10] if j == 0 else [0.6, 1, 2, 5, 10, 20, 30]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="upper right", frameon=True, framealpha=.9, edgecolor="#cccccc", fontsize=8)
    save(fig, "stochastic_bounds")


def plot_paths(label):
    raw = read(OUT / "paths.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.85), layout="constrained")
    x, y = np.meshgrid(np.linspace(-3, 1, 350), np.linspace(-2, 1.65, 350))
    points = np.stack([x, y], axis=-1)
    losses = np.einsum("...i,ij,...j->...", points, path_hessian(), points) / 2
    left.grid(False)
    left.contour(x, y, losses, levels=[.05, .2, .6, 1.5, 3, 6, 12, 24, 40],
                 colors="#bcc5cc", linewidths=.73)
    for method, color in COLORS.items():
        rows = [row for row in raw if row["method"] == method]
        assert len(rows) == PATH_STEPS + 1
        xx, yy, steps, values = [np.array([float(row[c]) for row in rows])
                                 for c in ("x", "y", "step", "loss")]
        left.plot(xx, yy, color=color, lw=1.4, marker="o", ms=2.4, markevery=5)
        right.semilogy(steps, values, color=color, lw=1.55, label=method)
    left.scatter(*PATH_START, marker="o", s=16, color="#202a36", zorder=5)
    left.scatter(0, 0, marker="*", s=58, color="#202a36", zorder=5)
    left.set(xlim=(-2.95,.9), ylim=(-1.8,1.65), xlabel="$x$", ylabel="$y$")
    left.set_aspect("equal", adjustable="box")
    right.set(xlim=(0, PATH_STEPS), xlabel=label("迭代步数", "Iterations"),
              ylabel=label("目标函数值", "Objective"))
    right.legend(ncol=2, loc="upper right", frameon=True, framealpha=.9, edgecolor="#cccccc", fontsize=7.6)
    save(fig, "quadratic_paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Use stored CSVs without rerunning the solvers.")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    TABLES.mkdir(exist_ok=True, parents=True)
    (ROOT / "paper/figures").mkdir(exist_ok=True, parents=True)
    if not args.plot_only:
        global torch, ns_quintic, polar, problem, value_grad
        import torch
        from optimizers import ns_quintic, polar
        from run_matrix import problem, value_grad
        config = dict(torch=str(torch.__version__), numpy=np.__version__, dtype="float64", device="cpu",
                      threads=torch.get_num_threads(), matrix_seeds=SEEDS, noise_seeds=NOISE_SEEDS,
                      deterministic_budgets=BUDGETS, stochastic_budgets=STOCHASTIC_BUDGETS,
                      alpha=ALPHA, radius_factor=RADIUS, epsilon_constant=EPSILON,
                      stochastic_problem_seed=842, batch=1, sigma=.5,
                      inner_depths=DEPTHS, inner_peak_lr=.01, inner_beta=.95, inner_steps=800,
                      path_start=PATH_START, path_hessian=path_hessian().tolist(), path_lr=PATH_LR,
                      path_steps=PATH_STEPS, path_beta=.95, path_adam_betas=[.9,.95], path_decay=0.)
        deterministic()
        stochastic()
        inner_depth()
        paths()
        (OUT / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    label = setup()
    format_bounds()
    plot_stochastic(label)
    plot_paths(label)


if __name__ == "__main__":
    main()
