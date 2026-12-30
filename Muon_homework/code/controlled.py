"""Two-layer paired comparison, with a separate deterministic replay for spectra."""
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from optimizers import Muon, ns_quintic, split_parameters
from train_lm import CFG, LanguageModel, data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "controlled"
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
SEEDS = (107, 229, 383)
GRID = {"AdamW": (0.0003, 0.001, 0.003, 0.006, 0.01),
        "Muon": (0.003, 0.01, 0.03, 0.06, 0.10)}
DEPTHS = (1, 3, 5, 8)
STEPS, BATCH, LENGTH, TUNE_SEED = 600, 16, 64, 739
TRACE_STEPS = (1, 100, 300, 600)
ORDERS = (("AdamW", "K5", "K1", "K8", "K3"),
          ("K3", "K8", "K1", "K5", "AdamW"),
          ("K1", "AdamW", "K3", "K5", "K8"))


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def batches(text, starts):
    indices = starts[:, None] + torch.arange(LENGTH)
    return list(zip(text[indices].split(32), text[indices + 1].split(32)))


def split_data():
    train, tail, meta = data()
    assert meta["sha256"] == DIGEST
    mid = len(tail) // 2
    tune, report = tail[:mid], tail[mid:]
    tune_starts = torch.arange(0, len(tune)-LENGTH, LENGTH)
    starts = torch.arange(0, len(report)-LENGTH, LENGTH)
    # The October report evaluated 128 windows in the whole tail.
    old_positions = torch.linspace(0, len(tail)-LENGTH-1, 128).long()
    starts = starts[((starts[:, None]+mid-old_positions).abs() > LENGTH).all(dim=1)]
    meta.update(tune_chars=len(tune), report_chars=len(report), tune_windows=len(tune_starts),
                report_windows=len(starts), report_starts_sha256=hashlib.sha256(
                    np.asarray(starts, dtype="<i8").tobytes()).hexdigest())
    return train, batches(tune, tune_starts), batches(report, starts), meta


@torch.inference_mode()
def score(model, evaluation):
    model.eval()
    total, n = 0., 0
    for x, y in evaluation:
        total += model(x, y)[1].item() * y.numel()
        n += y.numel()
    model.train()
    return total / n


def measure_directions(rows, names, seed, step):
    def observe(parameter, direction, actual):
        matrix = direction.double()
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        active = s > max(matrix.shape) * torch.finfo(matrix.dtype).eps * s[0]
        rank = int(active.sum())
        if not rank:
            raise ValueError("Observed a zero input; its alignment ratio is undefined")
        polar = u[:, active] @ vh[active]
        for k in DEPTHS:
            q = (actual if k == 5 else ns_quintic(direction, k)).double()
            diff = q-polar
            rows.append(dict(seed=seed, step=step, layer=names[id(parameter)], k=k,
                             rank=rank, rows=matrix.shape[0], cols=matrix.shape[1],
                             delta=torch.linalg.matrix_norm(diff, ord=2).item(),
                             alignment=((matrix*q).sum()/s.sum()).item(),
                             energy=(q.square().sum()/min(matrix.shape)).item(),
                             relative_f=(diff.norm()/math.sqrt(rank)).item()))
    return observe


def run(method, lr, seed, train, evaluation, vocab, *, tuning=False, trace=None,
        recipe=None, main_decay=0., qk_monitor=None, hidden_groups=None):
    torch.manual_seed(seed)
    model = LanguageModel(vocab).float()
    if qk_monitor is not None:
        for block in model.blocks:
            block.attn.logit_observer = qk_monitor.observe
    hidden, aux = split_parameters(model)
    aux_group = dict(params=aux, lr=CFG["auxiliary_lr"])
    adam_settings = dict(betas=(.9, .95), eps=1e-8, weight_decay=0., foreach=False)
    muon = None
    if method == "AdamW":
        opts = [torch.optim.AdamW([dict(params=hidden, lr=lr, weight_decay=main_decay),
                                   aux_group], **adam_settings)]
    else:
        k = 5 if recipe else int(method[1:])
        params = hidden_groups(hidden) if hidden_groups else hidden
        muon = Muon(params, lr=lr, beta=.95, ns_steps=k, nesterov=True,
                    weight_decay=main_decay, recipe=recipe or "Muon")
        opts = [muon, torch.optim.AdamW([aux_group], **adam_settings)]
    groups = [(group, group["lr"]) for opt in opts for group in opt.param_groups]
    names = {id(p): name for name, p in model.named_parameters()}
    generator = torch.Generator().manual_seed(seed+10000)
    offsets = torch.arange(LENGTH)
    elapsed, running_loss = 0., 0.
    rows = []
    interval = STEPS if tuning else 30
    for t in range(STEPS+1):
        if t % interval == 0:
            rows.append(dict(seed=seed, method=method, lr=lr, step=t, tokens=t*BATCH*LENGTH,
                             seconds=elapsed, ce=score(model, evaluation),
                             train_ce=running_loss/interval if t else ""))
            if qk_monitor is not None:
                rows[-1].update(qk_monitor.metrics())
            running_loss = 0.
        if t == STEPS:
            break
        if trace is not None:
            muon.direction_observer = (measure_directions(trace, names, seed, t+1)
                                       if t+1 in TRACE_STEPS else None)
        start_time = perf_counter()
        starts = torch.randint(len(train)-LENGTH, (BATCH,), generator=generator)
        idx = starts[:, None] + offsets
        x, y = train[idx], train[idx+1]
        scale = ((t+1)/30 if t < 30 else .1+.9*.5*(1+math.cos(math.pi*(t-30)/(STEPS-30))))
        for group, base in groups:
            group["lr"] = base*scale
        model.zero_grad(set_to_none=True)
        loss = model(x, y)[1]
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        for opt in opts:
            opt.step()
        if qk_monitor is not None:
            qk_monitor.finish_step()
        elapsed += perf_counter()-start_time
        running_loss += loss.item()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("all", "train", "trace"), default="all")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train, tune, report, meta = split_data()
    vocab = len(meta["vocab"])
    settings = OUT/"config.json"
    if args.stage != "trace":
        search = []
        for j in range(len(GRID["Muon"])):
            order = ("AdamW", "Muon") if j % 2 == 0 else ("Muon", "AdamW")
            for kind in order:
                method = "K5" if kind == "Muon" else "AdamW"
                lr = GRID[kind][j]
                row = run(method, lr, TUNE_SEED, train, tune, vocab, tuning=True)[-1]
                search.append(row)
                print("tune", method, lr, round(row["ce"],5), flush=True)
        write_csv(OUT/"tuning.csv", search)
        chosen = {m: min((r for r in search if r["method"]==m), key=lambda r:r["ce"])["lr"]
                  for m in ("AdamW", "K5")}
        config = dict(data=meta, chosen=chosen, steps=STEPS, context=LENGTH, batch=BATCH,
                      aux_lr=.001, decay=0., clip=1., warmup=30, report_interval=30,
                      seeds=SEEDS, tune_seed=TUNE_SEED, grid=GRID, orders=ORDERS, trace_steps=TRACE_STEPS,
                      torch=str(torch.__version__), numpy=np.__version__, threads=4, dtype="float32",
                      python=platform.python_version(), os=platform.platform())
        settings.write_text(json.dumps(config, indent=2)+"\n")
        for seed, order in zip(SEEDS, ORDERS):
            for method in order:
                lr = chosen["AdamW" if method=="AdamW" else "K5"]
                rows = run(method, lr, seed, train, report, vocab)
                write_csv(OUT/f"formal_{method}_{seed}.csv", rows)
                print("formal", seed, method, round(rows[-1]["ce"],5), round(rows[-1]["seconds"],2), flush=True)
    if args.stage != "train":
        chosen = json.loads(settings.read_text())["chosen"]
        trace = []
        for seed in SEEDS:
            rows = run("K5", chosen["K5"], seed, train, report, vocab, trace=trace)
            with (OUT/f"formal_K5_{seed}.csv").open() as f:
                expected = [float(row["ce"]) for row in csv.DictReader(f)]
            np.testing.assert_allclose([r["ce"] for r in rows], expected, rtol=0, atol=1e-6)
            print("trace replay",seed,"verified",len(rows),"checkpoints",flush=True)
        assert len(trace) == len(SEEDS)*len(TRACE_STEPS)*8*len(DEPTHS)
        write_csv(OUT/"directions.csv", trace)


if __name__ == "__main__":
    main()
