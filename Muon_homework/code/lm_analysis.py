"""Rebuild the paired comparisons, time budgets and attention diagnostics from CSV."""
import json

from controlled_figures import DATA, FIG, TABLES, read, save, setup, vals
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

FAMILY = DATA.parent / "family"
DEPTHS = (1, 3, 5, 8)
TARGETS = (2.30, 2.20, 2.10, 2.00)
METHODS = ("AdamW", "Muon", "Moonlight", "NorMuon", "KimiBase", "MuonClip")
TEAL, ORANGE, INK = "#0072B2", "#D55E00", "#222222"


def tabular(name, columns, header, rows):
    """Write a complete, compact table without its float or caption."""
    def line(cells):
        return " & ".join(map(str, cells)) + r" \\"

    output = [r"\begin{tabular}{@{}" + columns + r"@{}}", r"\toprule",
              line(header), r"\midrule"]
    output.extend(line(row) for row in rows)
    output.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / f"lm_{name}.tex").write_text("\n".join(output) + "\n", encoding="utf-8")


def load_runs(folder, prefix, seeds):
    runs = []
    for seed in seeds:
        path = folder / f"{prefix}_{seed}.csv"
        rows = read(path)
        np.testing.assert_array_equal(vals(rows, "step"), np.arange(0, 601, 30))
        np.testing.assert_array_equal(vals(rows, "tokens"), vals(rows, "step") * 1024)
        seconds = vals(rows, "seconds")
        if (not np.all(vals(rows, "seed") == seed) or not np.isfinite(vals(rows, "ce")).all()
                or seconds[0] != 0 or not np.all(np.diff(seconds) > 0)):
            raise ValueError(f"Invalid seed, loss or checkpoint time in {path}")
        runs.append(rows)
    return runs


def depth_budgets(cfg, label, macros):
    seeds = cfg["seeds"]
    runs = [load_runs(DATA, f"formal_K{k}", seeds) for k in DEPTHS]
    for trajectories in runs:
        if any(float(r[0]["lr"]) != cfg["chosen"]["K5"] for r in trajectories):
            raise ValueError("Depth comparison needs a shared peak learning rate")
        np.testing.assert_array_equal(vals([r[0] for r in trajectories], "ce"),
                                      vals([r[0] for r in runs[0]], "ce"))
    times = np.array([[float(r[-1]["seconds"]) for r in group] for group in runs])
    common = times.min()
    end = np.array([[float(r[-1]["ce"]) for r in group] for group in runs])
    same_time = np.array([[np.interp(common, vals(r, "seconds"), vals(r, "ce"))
                           for r in group] for group in runs])
    baseline = DEPTHS.index(5)
    rows = []
    for i, k in enumerate(DEPTHS):
        def difference(matrix):
            gap = (matrix[i] - matrix[baseline]).mean()
            return f"${gap:+.4f}$" if k != 5 else r"\textemdash"

        rows.append([k, f"{end[i].mean():.4f}", difference(end), f"{times[i].mean():.2f}",
                     f"{same_time[i].mean():.4f}", difference(same_time)])
    tabular("depth", "rrrrrr",
            [r"$K$", "600 步 CE", r"相对 $K=5$", "用时（秒）", "等时 CE", r"相对 $K=5$"], rows)
    macros["DepthSeconds"] = f"{common:.3f}"
    for name, values in zip(("One", "Three", "Five", "Eight"), same_time):
        macros["DepthTime" + name] = f"{values.mean():.4f}"

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.52), sharey=True, layout="constrained")
    x = np.arange(len(DEPTHS))
    positions = np.linspace(-0.12, 0.12, len(seeds))
    lower = min(end.min(), same_time.min())
    upper = max(end.max(), same_time.max())
    margin = max(0.01, (upper - lower) * .13)
    names = [label("固定训练步数（600 步）", "600 training steps"),
             label(f"固定训练时间（{common:.3f} 秒）", f"{common:.3f} training seconds")]
    for ax, values, color, title in zip(axes, (end, same_time), (TEAL, ORANGE), names):
        ax.set_title(title, color=INK, fontsize=10, pad=7)
        ax.xaxis.grid(False)
        ax.plot(x, values.mean(axis=1), lw=1.7, color=color, zorder=1)
        for dx, series in zip(positions, values.T):
            ax.scatter(x + dx, series, s=17, facecolors="white", edgecolors=INK, lw=.8, zorder=2)
        ax.scatter(x, values.mean(axis=1), s=30, marker="D", color=color, zorder=3)
        ax.set(xticks=x, xticklabels=DEPTHS, xlim=(-.37, len(x) - .63),
               ylim=(lower - margin, upper + margin),
               xlabel=label("正交化步数 K", "Orthogonalization steps K"))
    axes[0].set_ylabel(label("交叉熵（nat/字符）", "CE (nats/character)"))
    save(fig, "lm_depth_budget")


def first_crossing(rows, target):
    """Locate the first observed downward crossing, never extrapolating a miss."""
    ce = vals(rows, "ce")
    seconds = vals(rows, "seconds")
    reached = np.flatnonzero(ce <= target)
    if not reached.size:
        return None
    j = reached[0]
    if j == 0:
        return seconds[0]
    fraction = (ce[j - 1] - target) / (ce[j - 1] - ce[j])
    return seconds[j - 1] + fraction * (seconds[j] - seconds[j - 1])


def family_comparisons(cfg, macros):
    seeds = cfg["seeds"]
    runs = {name: load_runs(FAMILY, name, seeds) for name in (*METHODS, "adam_second", "equal_shrink")}
    target_rows = []
    goal_names = {"AdamW": "GoalAdam", "Muon": "GoalMuon", "Moonlight": "GoalMoon"}
    for name in METHODS:
        cells = ["Kimi-base" if name == "KimiBase" else name]
        for target in TARGETS:
            crossings = [first_crossing(r, target) for r in runs[name]]
            hits = [t for t in crossings if t is not None]
            mean = f"{np.mean(hits):.3f}" if hits else r"\textemdash{}"
            cells.append(f"{mean} ({len(hits)}/{len(seeds)})")
            if target == 2.1 and name in goal_names:
                macros[goal_names[name]] = mean
        target_rows.append(cells)
    tabular("targets", "lrrrr", ["配置"] + [f"CE {t:.2f}" for t in TARGETS], target_rows)

    labels = {"AdamW": "AdamW", "adam_second": "AdamW（次优档）",
              "Moonlight": "Moonlight", "equal_shrink": "Moonlight（匹配衰减）",
              "NorMuon": "NorMuon", "KimiBase": "Kimi-base", "MuonClip": "MuonClip"}
    base = runs["Muon"]
    pairs = []
    for name, display in labels.items():
        differences = []
        for run, reference in zip(runs[name], base):
            np.testing.assert_allclose(float(run[0]["ce"]), float(reference[0]["ce"]), atol=1e-6, rtol=0)
            if name == "equal_shrink":
                np.testing.assert_allclose(float(run[0]["lr"]) * float(run[0]["decay_hidden"]),
                                           float(reference[0]["lr"]) * cfg["decay_hidden"])
            differences.append(float(run[-1]["ce"]) - float(reference[-1]["ce"]))
        pairs.append([display, *[f"${v:+.5f}$" for v in differences],
                      f"${np.mean(differences):+.5f}$", f"{np.std(differences, ddof=1):.5f}"])
    tabular("pairs", "lrrrrr", ["相对基础 Muon", *seeds, "均差", "标准差"], pairs)


def layer_diagnostics(cfg):
    snapshots = [r for r in read(DATA / "directions.csv") if int(r["k"]) == 5]
    layers = {"attn.qkv.weight": "融合 QKV", "attn.proj.weight": "注意力输出",
              "mlp.0.weight": "前馈扩张", "mlp.2.weight": "前馈收缩"}
    rows = []
    for suffix, name in layers.items():
        group = [r for r in snapshots if r["layer"].endswith("." + suffix)]
        expected = {(seed, step, f"blocks.{block}.{suffix}") for seed in cfg["seeds"]
                    for step in cfg["trace_steps"] for block in (0, 1)}
        observed = {(int(r["seed"]), int(r["step"]), r["layer"]) for r in group}
        if len(group) != len(expected) or observed != expected:
            raise ValueError(f"Incomplete or duplicated matrix snapshots for {name}")
        (m, n), = {(r["rows"], r["cols"]) for r in group}
        delta = vals(group, "delta")
        rows.append([name, rf"${m}\times {n}$", f"{np.count_nonzero(delta >= .99)}/{len(group)}",
                     f"{np.median(delta):.7f}", f"{np.median(vals(group, 'alignment')):.4f}",
                     f"{np.median(vals(group, 'energy')):.4f}"])
    tabular("layers", "lrrrrr", ["权重块", "形状", r"$\delta\ge0.99$", r"$\delta$ 中位数",
                                r"$a$ 中位数", r"$b$ 中位数"], rows)


def attention_stress(cfg, label, macros):
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.52), layout="constrained")
    cases = [("KimiBase", "Off", "#D55E00", "-", "o"), ("MuonClip", "On", "#009E73", "--", "s")]
    for name, variant, color, style, marker in cases:
        runs = load_runs(FAMILY, "stress_" + name, cfg["seeds"])
        steps = vals(runs[0], "step")[1:]
        maxima = np.array([vals(r, "max_logit")[1:] for r in runs])
        events = np.array([np.diff(vals(r, "over_threshold")) for r in runs])
        counts = np.array([np.diff(vals(r, "head_steps")) for r in runs])
        if not np.all(counts == 30 * 8) or np.any(events < 0) or np.any(events > counts):
            raise ValueError(f"Inconsistent QK event counter for {name}")
        macros[f"Stress{variant}Pct"] = f"{100 * events.sum() / counts.sum():.1f}"
        macros[f"Stress{variant}Count"] = f"{int(events.sum()):,}"
        for ax, samples in zip(axes, (maxima, 100 * events / counts)):
            ax.fill_between(steps, samples.min(axis=0), samples.max(axis=0), color=color, alpha=.14, lw=0)
            ax.plot(steps, samples.mean(axis=0), color=color, ls=style, lw=1.5, marker=marker,
                    markersize=3.2, markevery=3, label="Kimi-base" if name == "KimiBase" else name)
            ax.set(xticks=np.arange(0, 601, 150), xlim=(0, 607),
                   xlabel=label("训练步数", "Training steps"))
    axes[0].set(yscale="log", ylabel=label("截至该步的最大 logit", "Running maximum logit"))
    axes[0].axhline(cfg["threshold"], color=INK, ls=":", lw=1)
    axes[0].legend(frameon=True, framealpha=.9, edgecolor="#cccccc", loc="lower right", fontsize=8)
    axes[1].set(ylim=(-3, 104), ylabel=label("每 30 步的越阈值比例", "Crossing rate per 30 steps"))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    save(fig, "lm_qk_rate")


def main():
    TABLES.mkdir(exist_ok=True, parents=True)
    FIG.mkdir(exist_ok=True, parents=True)
    family = json.loads((FAMILY / "config.json").read_text())
    depths = json.loads((DATA / "config.json").read_text())
    if family["data"] != depths["data"] or family["seeds"] != depths["seeds"]:
        raise ValueError("The two experiments use different evaluation windows or seeds")
    label = setup()
    macros = {}
    depth_budgets(depths, label, macros)
    family_comparisons(family, macros)
    layer_diagnostics(depths)
    attention_stress(family, label, macros)
    content = "".join(r"\newcommand{\%s}{%s}" % (name, value) + "\n" for name, value in macros.items())
    (TABLES / "lm_macros.tex").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
