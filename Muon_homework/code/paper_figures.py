"""Build the paper figures and tables directly from the supplied raw logs."""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from controlled_figures import diagnostics, synthetic, setup, training, MACROS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "code" / "results"
FAMILY = RESULTS / "family"
TABLES, FIG = ROOT / "paper" / "tables", ROOT / "paper" / "figures"
COLORS = {"AdamW":"#4D4D4D", "Muon":"#0072B2", "Moonlight":"#D55E00",
          "NorMuon":"#009E73", "KimiBase":"#882255", "MuonClip":"#882255"}
NAMES = {"AdamW":"AdamW", "Muon":"Muon", "Moonlight":"Moonlight",
         "NorMuon":"NorMuon", "KimiBase":"Kimi-base", "MuonClip":"MuonClip"}
SYMBOL = {"AdamW":"Adam","Muon":"Muon","Moonlight":"Moon",
          "NorMuon":"Nor","KimiBase":"Kimi","MuonClip":"Clip"}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def vector(rows, key):
    return np.array([float(row[key]) for row in rows])


def table(key, rows):
    (TABLES/f"{key}.tex").write_text("".join(" & ".join(map(str, row))+r" \\"+"\n" for row in rows))


def figure(fig, name):
    fig.savefig(FIG/f"{name}.pdf", bbox_inches="tight", pad_inches=.045,
                metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


def macros(path, values):
    path.write_text("".join(r"\newcommand{\%s}{%s}" % (k,v)+"\n" for k,v in values.items()))


def matrix_figures(label):
    m = json.loads((RESULTS/"matrix.json").read_text())
    methods = ["GD", "Momentum", "AdamW", "Polar", "Muon-NS5"]
    colors = ["#7F7F7F","#56B4E9","#0072B2","#009E73","#D55E00"]
    styles = ["--",":","-.","--","-"]
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.45),sharey=True,layout="constrained")
    rows=[]
    for name,color,ls in zip(methods,colors,styles):
        cells=[name]
        for ax,k in zip(axes,(1,10,100)):
            runs=[r["rows"] for r in m["runs"] if r["kappa"]==k and r["method"]==name]
            means=np.mean([vector(r,"loss") for r in runs],axis=0)
            cells.append(f"{means[-1]:.2e}")
            ax.semilogy(vector(runs[0],"step"),np.maximum(1e-16,means),color=color,ls=ls,lw=1.55,label=name)
            ax.set(title=rf"$\kappa(A)={k}$",xlabel=label("迭代步数","Steps"),ylim=(5e-17,10))
        rows.append(cells)
    axes[0].set_ylabel(label("目标函数差距","Objective gap"))
    axes[1].legend(frameon=True,framealpha=.9,edgecolor="#cccccc",loc="lower left",fontsize=7.2)
    figure(fig,"matrix_curves")
    table("matrix_rows",rows)
    rates=[]
    for n in (50,100,200,400,800,1600):
        group=[r for r in m["rates"] if r["T"]==n]
        assert len(group)==3 and all(r["mean_grad_nuclear"] <= r["bound"]+1e-10 for r in group)
        rates.append([n, np.mean([r["mean_grad_nuclear"] for r in group]),
                      np.mean([r["bound"] for r in group])])
    table("rates_wide", [["预算 "+r"$T$"]+[row[0] for row in rates],
                         ["实测平均核范数"]+[f"{row[1]:.4f}" for row in rates],
                         ["理论上界"]+[f"{row[2]:.4f}" for row in rates]])
    assert m["checks"]["max_descent_violation"]<1e-10


def report_family(label):
    cfg=json.loads((FAMILY/"config.json").read_text())
    methods=list(cfg["grid"])
    seeds=cfg["seeds"]
    tune=read(FAMILY/"tuning.csv")
    assert len(tune)==5*len(methods)
    runs={m:[read(FAMILY/f"{m}_{s}.csv") for s in seeds] for m in methods}
    x=np.arange(0,cfg["steps"]+1,30)
    ce={m:np.stack([vector(r,"ce") for r in runs[m]]) for m in methods}
    final={m:curves[:,-1] for m,curves in ce.items()}
    for i in range(len(seeds)):
        assert len({ce[m][i,0] for m in methods})==1
    tstar=min(float(r[-1]["seconds"]) for rr in runs.values() for r in rr)
    stat={"FCommon":f"{tstar:.2f}"}
    rows=[]; search=[]; timing=[]
    for m in methods:
        lr=cfg["chosen"][m]
        entries=sorted((r for r in tune if r["method"]==m),key=lambda r:float(r["lr"]))
        assert float(min(entries,key=lambda r:float(r["ce"]))["lr"])==lr
        losses=final[m]; times=[]
        at_common=[]
        for i,r in enumerate(runs[m]):
            np.testing.assert_array_equal(vector(r,"step"),x)
            np.testing.assert_array_equal(vector(r,"tokens"),x*cfg["batch"]*cfg["context"])
            assert int(r[0]["seed"])==seeds[i] and float(r[0]["lr"])==lr
            assert np.all(np.diff(vector(r,"seconds"))>0) and np.isfinite(ce[m][i]).all()
            times.append(float(r[-1]["seconds"]))
            at_common.append(np.interp(tstar,vector(r,"seconds"),vector(r,"ce")))
        name=SYMBOL[m]
        stat["FA"+name]=f"{losses.mean():.4f}"
        stat["FT"+name]=f"{np.mean(times):.2f}"
        stat["FC"+name]=f"{np.mean(at_common):.4f}"
        stat["FD"+name]=f"{(losses-final['Muon']).mean():+.4f}"
        rows.append([NAMES[m],f"{lr:g}",*[f"{v:.4f}" for v in losses],
                     f"{losses.mean():.4f}",f"{losses.std(ddof=1):.4f}",f"{np.mean(times):.2f}"])
        scales=[(t+1)/30 if t<30 else .1+.45*(1+math.cos(math.pi*(t-30)/570))
                for t in range(cfg["steps"])]
        shrink=math.prod(1-lr*s*cfg["decay_hidden"] for s in scales)
        timing.append([NAMES[m],f"{np.mean(at_common):.4f}",f"{shrink:.4f}"])
        def cell(r):
            val=f"{float(r['ce']):.4f}"
            return r"\textbf{"+val+"}" if float(r["lr"])==lr else val
        search.append([NAMES[m],*[cell(r) for r in entries]])
    table("family_final",rows); table("family_time",timing); table("family_tune",search)
    fig,(left,right)=plt.subplots(1,2,figsize=(7.05,2.82),layout="constrained",
                                 gridspec_kw={"width_ratios":[1.17,1]})
    identical=np.array_equal(ce["MuonClip"],ce["KimiBase"])
    plotted=[m for m in methods if not (m=="KimiBase" and identical)]
    for m in plotted:
        title="MuonClip / Kimi-base" if identical and m=="MuonClip" else NAMES[m]
        left.plot(x,ce[m].mean(axis=0),color=COLORS[m],label=title,lw=1.7)
    left.set(xlabel=label("训练步数","Training steps"),ylabel=label("交叉熵（nat/字符）","CE (nats/char)"))
    left.legend(frameon=True,framealpha=.9,edgecolor="#cccccc",fontsize=7.4,loc="upper right")
    groups=[m for m in plotted if m not in {"AdamW","Muon"}]
    right.axvline(0,lw=.9,color="#777777",ls="--")
    for j,m in enumerate(groups):
        differences=final[m]-final["Muon"]
        right.scatter(differences,np.array([j]*3)+[-.10,0,.10],s=20,
                      edgecolor=COLORS[m],facecolor="white",zorder=3)
        right.scatter(differences.mean(),j,s=32,marker="D",color=COLORS[m],zorder=4)
    right.set(yticks=np.arange(len(groups)),yticklabels=[NAMES[m] for m in groups],
              xlabel=label("终点交叉熵减去基础 Muon","Final CE minus base Muon"),
              ylim=(-.5,len(groups)-.5))
    right.invert_yaxis()
    figure(fig,"family_training")
    checks=cfg["checks"]
    np.testing.assert_allclose(checks["qk_after"],[100,50])
    formal=runs["MuonClip"]
    stress={m:[read(FAMILY/f"stress_{m}_{s}.csv") for s in seeds] for m in ("KimiBase","MuonClip")}
    pairs=[]
    for i,s in enumerate(seeds):
        for m,rr in stress.items():
            assert float(rr[i][0]["lr"])==max(cfg["grid"][m])
            assert int(rr[i][-1]["head_steps"])==cfg["steps"]*8
            assert rr[i][0]["ce"]==formal[i][0]["ce"]
        before,after=[stress[m][i][-1] for m in ("KimiBase","MuonClip")]
        pairs.append([s, *[f"{float(r['max_logit']):.1f}" for r in (before,after)],
                      *[r["over_threshold"] for r in (before,after)],
                      *[f"{float(r['ce']):.4f}" for r in (before,after)]])
    table("stress_final",pairs)
    stat["FHeadSteps"]=f"{sum(int(r[-1]['head_steps']) for r in formal):,}"
    stat["FEvents"]=str(sum(int(r[-1]["over_threshold"]) for r in formal))
    stat["FPeak"]=f"{max(float(r[-1]['max_logit']) for r in formal):.1f}"
    stat["FStressBase"]=f"{np.mean([float(r[-1]['ce']) for r in stress['KimiBase']]):.4f}"
    stat["FStressClip"]=f"{np.mean([float(r[-1]['ce']) for r in stress['MuonClip']]):.4f}"
    stat["FStressMaxBase"]=f"{max(float(r[-1]['max_logit']) for r in stress['KimiBase']):,.0f}"
    stat["FStressMaxClip"]=f"{max(float(r[-1]['max_logit']) for r in stress['MuonClip']):.0f}"
    for prefix, key in (("adam_second","FSAdam"),("equal_shrink","FSShape")):
        case=[read(FAMILY/f"{prefix}_{s}.csv") for s in seeds]
        for i, trajectory in enumerate(case):
            assert float(trajectory[0]["ce"])==ce["Muon"][i,0]
            np.testing.assert_array_equal(vector(trajectory,"step"),x)
        stat[key]=f"{np.mean([float(r[-1]['ce']) for r in case]):.4f}"
    macros(TABLES/"family_macros.tex",stat)
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.38),layout="constrained")
    for m,color in (("KimiBase","#ab4f30"),("MuonClip","#147678")):
        for ax,key in zip(axes,("max_logit","over_threshold")):
            curves=np.stack([vector(r,key) for r in stress[m]])
            ax.fill_between(x[1:],curves[:,1:].min(axis=0),curves[:,1:].max(axis=0),color=color,alpha=.14)
            ax.plot(x[1:],curves[:,1:].mean(axis=0),color=color,lw=1.55,label=NAMES[m])
            ax.set_xlabel(label("训练步数","Training steps"))
    axes[0].set(yscale="log",ylabel=label("截至该步的最大 logit","Running maximum logit"))
    axes[0].axhline(100,color="#666666",ls="--",lw=.8)
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].set_ylabel(label("累计越阈值的头次","Cumulative head-step crossings"))
    plt.close(fig)


if __name__=="__main__":
    TABLES.mkdir(exist_ok=True, parents=True); FIG.mkdir(exist_ok=True, parents=True)
    label=setup()
    matrix_figures(label)
    training(label); diagnostics(label); synthetic(label)
    macros(TABLES/"controlled_macros.tex",MACROS)
    report_family(label)

