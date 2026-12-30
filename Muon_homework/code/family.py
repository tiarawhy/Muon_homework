"""Paired comparison of Muon recipes on the same small causal language model."""
import argparse
import json
import math
import platform

import numpy as np
import torch

from controlled import (BATCH, LENGTH, ROOT, SEEDS, STEPS, TUNE_SEED,
                        run, split_data, write_csv)
from optimizers import normuon_rows

OUT = ROOT / "results" / "family"
BASE_GRID = (.003, .01, .03, .06, .10)
SCALED_GRID = (.001, .003, .01, .02, .04)
GRID = {"AdamW": (.0003, .001, .003, .006, .01), "Muon": BASE_GRID,
        "Moonlight": SCALED_GRID, "NorMuon": BASE_GRID,
        "KimiBase": SCALED_GRID, "MuonClip": SCALED_GRID}
METHODS = tuple(GRID)
ORDERS = (METHODS, tuple(reversed(METHODS)), METHODS[3:] + METHODS[:3])
DECAY, THRESHOLD = .01, 100.


@torch.no_grad()
def rescale_heads(weight, maxima, threshold):
    """Fused Q,K,V are stacked in this order. Preserve V and inactive heads."""
    active = maxima > threshold
    if active.any():
        factors = torch.sqrt(threshold / maxima.clamp_min(threshold))
        head_width = weight.shape[0] // (3 * len(maxima))
        qkv = weight.view(3, len(maxima), head_width, weight.shape[1])
        qkv[:2].mul_(factors.view(1, -1, 1, 1))


class QKMonitor:
    def __init__(self, clip):
        self.clip = clip
        self.pending = {}
        self.mask = None
        self.maximum = 0.
        self.crossings = self.observations = 0

    @torch.no_grad()
    def observe(self, layer, q, k):
        length = q.size(-2)
        if self.mask is None or self.mask.size(0) != length:
            self.mask = torch.ones(length, length, device=q.device, dtype=torch.bool).triu(1)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        self.pending[layer] = logits.masked_fill_(self.mask, -torch.inf).amax(dim=(0, 2, 3))

    def finish_step(self):
        for layer, maxima in self.pending.items():
            self.observations += maxima.numel()
            self.crossings += int((maxima > THRESHOLD).sum())
            self.maximum = max(self.maximum, float(maxima.max()))
            if self.clip:
                rescale_heads(layer.qkv.weight, maxima, THRESHOLD)
        self.pending.clear()

    def metrics(self):
        return dict(head_steps=self.observations, over_threshold=self.crossings,
                    max_logit=self.maximum)


def checks():
    q = torch.tensor([[4., 0.], [0., 1.], [0., 0.]], dtype=torch.float64)
    normalized = normuon_rows(q, torch.zeros_like(q[:, :1]), .95)
    torch.testing.assert_close(normalized.norm(), q.norm())
    torch.testing.assert_close(normalized[0].norm(), normalized[1].norm())
    torch.testing.assert_close(normalized[2], q[2])
    w = torch.ones(12, 2, dtype=torch.float64)
    rescale_heads(w, torch.tensor([200., 50.], dtype=w.dtype), 100.)
    factors = w.view(3, 2, 2, 2)[:, :, 0, 0]
    after = factors[0] * factors[1] * torch.tensor([200., 50.], dtype=w.dtype)
    torch.testing.assert_close(after, torch.tensor([100., 50.], dtype=w.dtype))
    torch.testing.assert_close(factors[2], torch.ones_like(factors[2]))
    return dict(qk_before=[200., 50.], qk_after=after.tolist(),
                value_factors=factors[2].tolist(),
                normuon_raw_norm=q.norm().item(), normuon_adjusted_norm=normalized.norm().item())


def fit(method, lr, seed, train, evaluation, vocab, tuning, decay=DECAY):
    observe = method in {"KimiBase", "MuonClip"}
    return run(method, lr, seed, train, evaluation, vocab, tuning=tuning,
               recipe=None if method == "AdamW" else method, main_decay=decay,
               qk_monitor=QKMonitor(clip=method == "MuonClip") if observe else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--stress", action="store_true",
                    help="Run the Kimi update pair at the largest existing candidate LR.")
    group.add_argument("--sensitivity", action="store_true",
                       help="Compare AdamW's second tuning choice and matched cumulative shrinkage.")
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    OUT.mkdir(exist_ok=True, parents=True)
    diagnostics = checks()
    train, tune, report, meta = split_data()
    vocab = len(meta["vocab"])
    if args.sensitivity:
        import csv
        config = json.loads((OUT/"config.json").read_text())
        chosen = config["chosen"]
        with (OUT/"tuning.csv").open() as handle:
            options = sorted((r for r in csv.DictReader(handle) if r["method"] == "AdamW"),
                             key=lambda r: float(r["ce"]))
        second = float(options[1]["lr"])
        matched = DECAY * chosen["Muon"] / chosen["Moonlight"]
        cases = (("adam_second", "AdamW", second, DECAY),
                 ("equal_shrink", "Moonlight", chosen["Moonlight"], matched))
        for i, seed in enumerate(SEEDS):
            for name, method, lr, wd in (cases if i % 2 == 0 else cases[::-1]):
                rows = fit(method, lr, seed, train, report, vocab, False, decay=wd)
                for row in rows:
                    row["decay_hidden"] = wd
                write_csv(OUT/f"{name}_{seed}.csv", rows)
                print("sensitivity", seed, method, lr, wd, round(rows[-1]["ce"],5), flush=True)
        return
    if args.stress:
        for i, seed in enumerate(SEEDS):
            pair = ("KimiBase", "MuonClip") if i % 2 == 0 else ("MuonClip", "KimiBase")
            for method in pair:
                lr = max(GRID[method])
                rows = fit(method, lr, seed, train, report, vocab, False)
                write_csv(OUT/f"stress_{method}_{seed}.csv", rows)
                print("stress", seed, method, round(rows[-1]["ce"], 4),
                      rows[-1]["over_threshold"], round(rows[-1]["max_logit"], 2), flush=True)
        return
    trials = []
    for j in range(5):
        for method in METHODS[j:] + METHODS[:j]:
            row = fit(method, GRID[method][j], TUNE_SEED, train, tune, vocab, True)[-1]
            trials.append({k: row.get(k, "") for k in
                           ("method","lr","seed","step","tokens","ce","seconds",
                            "head_steps","over_threshold","max_logit")})
            print("tune", method, row["lr"], round(row["ce"], 5), flush=True)
    write_csv(OUT/"tuning.csv", trials)
    chosen = {m: min((r for r in trials if r["method"] == m), key=lambda r: r["ce"])["lr"]
              for m in METHODS}
    config = dict(grid=GRID, chosen=chosen, tune_seed=TUNE_SEED, seeds=SEEDS, orders=ORDERS,
                  steps=STEPS, context=LENGTH, batch=BATCH, data=meta, decay_hidden=DECAY,
                  decay_aux=0., aux_lr=.001, momentum=.95, row_beta=.95, ns_steps=5,
                  threshold=THRESHOLD, threads=4, device="cpu", dtype="float32",
                  torch=str(torch.__version__), numpy=np.__version__, python=platform.python_version(),
                  platform=platform.platform(), checks=diagnostics)
    (OUT/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    for seed, order in zip(SEEDS, ORDERS):
        for method in order:
            rows = fit(method, chosen[method], seed, train, report, vocab, False)
            write_csv(OUT/f"{method}_{seed}.csv", rows)
            print("report", seed, method, round(rows[-1]["ce"],5),
                  round(rows[-1]["seconds"],2), rows[-1].get("over_threshold",""), flush=True)


if __name__ == "__main__":
    main()
