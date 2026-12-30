"""Verify the two terms in the stochastic EMA recursion on a quadratic."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "results" / "controlled"
M, N, T, SIGMA, ETA = 12, 6, 256, .50, .008
BURN = T//2


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    problem = np.random.default_rng(842)
    u, _ = np.linalg.qr(problem.normal(size=(18, M)))
    v, _ = np.linalg.qr(problem.normal(size=(M, M)))
    a = (u*np.geomspace(1, .1, M))@v.T
    hessian = a.T@a
    target = problem.normal(size=(M, N))
    rows = []
    for seed in range(24):
        base_noise = np.random.default_rng(9000+seed).normal(size=(T, M, N))/np.sqrt(M*N)
        for batch in (1, 16):
            errors = base_noise*SIGMA/np.sqrt(batch)
            for beta in (0., .8, .95):
                w = np.zeros_like(target)
                noise_energy, drift_norms, gradients = [], [], []
                for t in range(T):
                    h = hessian@(w-target)
                    g = h+errors[t]
                    if t == 0:
                        moment, z = g.copy(), errors[t].copy()
                        d = np.zeros_like(h)
                    else:
                        moment = beta*moment+(1-beta)*g
                        z = beta*z+(1-beta)*errors[t]
                        d = beta*(d+previous_h-h)
                    if np.max(np.abs((moment-h)-(z+d))) > 2e-12:
                        raise AssertionError("The noise/drift decomposition is inconsistent")
                    if t >= BURN:
                        noise_energy.append(float(np.sum(z*z)))
                        drift_norms.append(float(np.linalg.norm(d)))
                    gradients.append(float(np.linalg.svd(h,compute_uv=False).sum()))
                    left,s,right = np.linalg.svd(moment,full_matrices=False)
                    nonzero = s > max(moment.shape)*np.finfo(float).eps*s[0]
                    w -= ETA*(left[:,nonzero]@right[nonzero])
                    previous_h = h
                steps = np.arange(BURN,T)
                square = beta**(2*steps)
                exact_rms = SIGMA/np.sqrt(batch)*np.sqrt(np.mean(
                    square + (1-beta)/(1+beta)*(1-square)))
                rows.append(dict(seed=9000+seed, batch=batch, beta=beta, steps=T, eta=ETA,
                                 sigma=SIGMA, tail_start=BURN, noise_ms=np.mean(noise_energy),
                                 noise_rms_theory=exact_rms, mean_drift=np.mean(drift_norms),
                                 mean_gradient_nuclear=np.mean(gradients)))
    path = OUT/"noise.csv"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    print(len(rows), "seed and condition summaries")


if __name__ == "__main__":
    main()
