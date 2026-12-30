"""Summarize paired runs and direction diagnostics; emit every new report number."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA, TABLES, FIG = ROOT/"code/results/controlled", ROOT/"paper/tables", ROOT/"paper/figures"
COLORS = ["#4D4D4D", "#56B4E9", "#E69F00", "#0072B2", "#D55E00"]
MACROS = {}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def vals(rows,key):
    return np.asarray([float(x[key]) for x in rows])


def table(name, rows):
    (TABLES/(name+".tex")).write_text("".join(" & ".join(str(v) for v in row)+r" \\"+"\n" for row in rows))


def save(fig, name):
    fig.savefig(FIG/(name+".pdf"), bbox_inches="tight", pad_inches=.05,
                metadata={"CreationDate":None,"ModDate":None})
    plt.close(fig)


def setup():
    available = {f.name for f in font_manager.fontManager.ttflist}
    cn = next((f for f in ("Arial Unicode MS","Microsoft YaHei","Noto Sans CJK SC") if f in available),None)
    plt.rcParams.update({"font.family":[cn or "DejaVu Sans","DejaVu Sans"],"font.size":9.2,
                         "legend.fontsize":8,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.grid":True,"grid.alpha":.26,"grid.linestyle":"--",
                         "axes.unicode_minus":False,"pdf.fonttype":42})
    return lambda zh,en: zh if cn else en


def training(label):
    cfg = json.loads((DATA/"config.json").read_text())
    seeds = cfg["seeds"]
    methods = ("AdamW","K1","K3","K5","K8")
    all_runs = {m:[read(DATA/f"formal_{m}_{s}.csv") for s in seeds] for m in methods}
    for i in range(len(seeds)):
        assert len({group[i][0]["ce"] for group in all_runs.values()}) == 1
    def endpoints(method,key):
        return np.array([float(run[-1][key]) for run in all_runs[method]])
    adam,mu = endpoints("AdamW","ce"),endpoints("K5","ce")
    ta,tm = endpoints("AdamW","seconds"),endpoints("K5","seconds")
    time = min(ta.min(),tm.min())
    common = {}
    fig,axes = plt.subplots(1,2,figsize=(7.1,2.60),sharey=True,layout="constrained")
    grid = np.linspace(0,time,121)
    for m,color,name in (("AdamW",COLORS[0],"AdamW"),("K5",COLORS[3],"Muon (K=5)")):
        runs = all_runs[m]
        curves = np.stack([vals(run,"ce") for run in runs])
        at_time = np.stack([np.interp(grid,vals(run,"seconds"),vals(run,"ce")) for run in runs])
        common[m] = at_time[:,-1]
        for ax,xs,ys in zip(axes,(vals(runs[0],"tokens")/1000,grid),(curves,at_time)):
            avg,sd = ys.mean(axis=0),ys.std(axis=0,ddof=1)
            ax.plot(xs,avg,color=color,label=name,lw=1.8)
            ax.fill_between(xs,avg-sd,avg+sd,color=color,alpha=.16,linewidth=0)
    axes[0].set(xlabel=label("已训练字符（千）","Training characters (thousands)"),
                ylabel=label("报告段交叉熵（nat/字符）","Report CE (nats/character)"))
    axes[1].set_xlabel(label("训练用时（秒）","Training time (seconds)"))
    axes[0].legend(frameon=False)
    axes[1].axvline(time,color="#545b66",ls=":",lw=1)
    plt.close(fig)
    gaps = common["K5"]-common["AdamW"]
    table("controlled_pairs", [[s,f"{a:.4f}",f"{m:.4f}",f"{m-a:+.4f}",
                                f"{x:.2f}",f"{y:.2f}",f"{g:+.4f}"]
                               for s,a,m,x,y,g in zip(seeds,adam,mu,ta,tm,gaps)])
    MACROS.update(TuneWins=str(cfg["data"]["tune_windows"]),ReportWins=str(cfg["data"]["report_windows"]),
                  ReportChars=f'{cfg["data"]["report_windows"]*cfg["context"]:,}',
                  ALR=str(cfg["chosen"]["AdamW"]),MLR=str(cfg["chosen"]["K5"]),
                  AEnd=f"{adam.mean():.4f}",MEnd=f"{mu.mean():.4f}",
                  GapTok=f"{(mu-adam).mean():+.4f}",GapTokSD=f"{(mu-adam).std(ddof=1):.4f}",
                  ATime=f"{ta.mean():.2f}",MTime=f"{tm.mean():.2f}",
                  AtCommon=f'{common["AdamW"].mean():.4f}',MtCommon=f'{common["K5"].mean():.4f}',
                  Common=f"{time:.2f}",GapSec=f"{gaps.mean():+.4f}",GapSecSD=f"{gaps.std(ddof=1):.4f}",
                  TimeExtra=f"{(tm.mean()/ta.mean()-1)*100:.1f}")
    tuning = read(DATA/"tuning.csv")
    opt = cfg["chosen"]
    def search_pair(row,m):
        value = f'{float(row["ce"]):.4f}'
        return [row["lr"],r"\textbf{"+value+"}" if float(row["lr"]) == opt[m] else value]
    arows, mrows = ([r for r in tuning if r["method"]==m] for m in ("AdamW","K5"))
    table("controlled_tune",[search_pair(a,"AdamW")+search_pair(m,"K5") for a,m in zip(arows,mrows)])
    rows = []
    for m in methods[1:]:
        end,sec=endpoints(m,"ce"),endpoints(m,"seconds")
        rows.append([m[1:],*[f"{v:.4f}" for v in end],f"{end.mean():.4f}",f"{end.std(ddof=1):.4f}",
                     f"{(end-mu).mean():+.4f}",f"{sec.mean():.2f}"])
    table("controlled_depth",rows)
    MACROS.update(EightGain=f'{(mu-endpoints("K8","ce")).mean():.4f}',
                  EightTime=f'{endpoints("K8","seconds").mean():.2f}')
    target_rows = []
    for target in (2.3, 2.1, 2.0):
        cells = [f"{target:.1f}"]
        for method in ("AdamW","K5"):
            observed = []
            for run in all_runs[method]:
                ce = vals(run,"ce")
                crossing = np.flatnonzero(ce<=target)
                if crossing.size:
                    j = int(crossing[0])
                    if j == 0:
                        observed.append(0.)
                    else:
                        fraction = (ce[j-1]-target)/(ce[j-1]-ce[j])
                        times = vals(run,"seconds")
                        observed.append(times[j-1]+fraction*(times[j]-times[j-1]))
            cells.extend([f"{len(observed)}/{len(seeds)}",
                          f"{np.mean(observed):.2f}" if observed else r"\textemdash{}"])
        target_rows.append(cells)
    table("loss_targets",target_rows)
    return cfg


def diagnostics(label):
    raw = read(DATA/"directions.csv")
    summary = []
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.80),layout="constrained")
    fields = (("delta",label("谱范数误差","Spectral error")),("alignment",label("动量对齐比","Momentum alignment")))
    for ax,(field,title) in zip(axes,fields):
        series = [vals([r for r in raw if int(r["k"])==k],field) for k in (1,3,5,8)]
        ax.boxplot(series,tick_labels=["1","3","5","8"],whis=(0,100),patch_artist=True,
                   boxprops=dict(facecolor="#c9e6df",edgecolor="#226767"),
                   medianprops=dict(color="#944526",linewidth=1.6))
        ax.set(xlabel=label("正交化步数 K","Orthogonalization steps K"),ylabel=title)
    plt.close(fig)
    for k in (1,3,5,8):
        rr = [r for r in raw if int(r["k"])==k]
        d,a,b = [vals(rr,key) for key in ("delta","alignment","energy")]
        assert len(d)==96
        summary.append([k,f"{np.median(d):.7f}",f"{d.max():.8f}",f"{a.min():.4f}",
                        f"{np.median(a):.4f}",f"{np.median(b):.4f}"])
        if k==5:
            MACROS.update(DMax=f"{d.max():.8f}",DMed=f"{np.median(d):.7f}",
                          DNear=str(int((d>=.99).sum())),AMin=f"{a.min():.4f}",AMed=f"{np.median(a):.4f}")
    table("trace_depth",summary)


def synthetic(label):
    old = json.loads((ROOT/"code/results/matrix.json").read_text())
    initial = np.array(old["input_spectrum"])
    initial /= np.linalg.norm(initial)+1e-7
    mode = np.arange(1,len(initial)+1)
    fig,ax=plt.subplots(figsize=(5.75,2.3),layout="constrained")
    ax.semilogy(mode,initial,":",color="#4D4D4D",lw=1.3,label=label("归一化输入","Normalized input"))
    for row,color in zip(old["ns"],COLORS[1:]):
        response = initial.copy()
        for _ in range(row["k"]):
            response = 3.4445*response-4.7750*response**3+2.0315*response**5
        np.testing.assert_allclose(np.sort(np.abs(response))[::-1],row["singular_values"],atol=1e-9,rtol=1e-7)
        ax.semilogy(mode,response,color=color,label=f'K={row["k"]}',lw=1.6)
    ax.axhline(1,color="#333333",ls="--",lw=.85,alpha=.7)
    ax.set(xlabel=label("输入奇异方向编号","Input singular mode"),ylabel=label("方向幅度（对数）","Directional amplitude (log)"))
    ax.legend(ncol=3,loc="lower left",frameon=True,framealpha=.9,edgecolor="#cccccc")
    save(fig,"modes_aligned")
    rows=read(DATA/"noise.csv")
    result=[]
    for batch in (1,16):
        for beta in (0.,.8,.95):
            group=[r for r in rows if int(r["batch"])==batch and float(r["beta"])==beta]
            assert len(group)==24
            result.append([batch,f"{beta:.2f}",f'{np.sqrt(vals(group,"noise_ms").mean()):.4f}',
                           f'{float(group[0]["noise_rms_theory"]):.4f}',f'{vals(group,"mean_drift").mean():.4f}',
                           f'{vals(group,"mean_gradient_nuclear").mean():.4f}'])
    table("noise_results",result)


if __name__=="__main__":
    label=setup()
    training(label)
    diagnostics(label)
    synthetic(label)
    (TABLES/"controlled_macros.tex").write_text("".join(
        f"\\newcommand{{\\{key}}}{{{v}}}\n" for key,v in MACROS.items()))
