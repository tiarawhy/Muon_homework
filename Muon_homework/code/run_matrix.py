"""Reproduce controlled matrix experiments and theorem/NS checks."""
from pathlib import Path
import json, math, time
import numpy as np
import torch
from optimizers import polar, ns_quintic

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)


def problem(seed, kappa, m=24, n=12):
    rng = torch.Generator().manual_seed(seed)
    u, _ = torch.linalg.qr(torch.randn(m,m,generator=rng))
    v, _ = torch.linalg.qr(torch.randn(m,m,generator=rng))
    a = (u*torch.logspace(0, -math.log10(kappa), m)) @ v.T
    target = torch.randn(m,n,generator=rng)/math.sqrt(m)
    return a, a@target, torch.zeros(m,n)


def value_grad(a,b,w):
    z = a@w-b
    return float(0.5*(z*z).sum()), a.T@z


def run(seed,kappa,method,lr,steps=800):
    a,b,w=problem(seed,kappa)
    m=torch.zeros_like(w);v=torch.zeros_like(w)
    rows=[]
    start=time.perf_counter()
    for t in range(steps+1):
        f,g=value_grad(a,b,w)
        if t%20==0 or t==steps:
            rows.append(dict(step=t,loss=f,grad=float(g.norm()),elapsed=time.perf_counter()-start))
        if t==steps: break
        eta=lr*(0.05+0.95*0.5*(1+math.cos(math.pi*t/steps)))
        if method=='GD': d=g
        elif method=='Momentum':
            m=.9*m+.1*g;d=m
        elif method=='AdamW':
            m=.9*m+.1*g;v=.95*v+.05*g*g
            d=(m/(1-.9**(t+1)))/(torch.sqrt(v/(1-.95**(t+1)))+1e-8)
        elif method=='Polar': d=polar(g)
        elif method=='Muon-NS5':
            m=.95*m+.05*g;d=ns_quintic(m,5)
        w=w-eta*d
    return rows


def main():
    grids={'GD':[.3,1.,1.8],'Momentum':[.3,1.,1.8],
           'AdamW':[.003,.01,.03],'Polar':[.003,.01,.03],
           'Muon-NS5':[.003,.01,.03]}
    tuning=[];runs=[]
    for kappa in [1,10,100]:
        for method,grid in grids.items():
            scores=[]
            for lr in grid:
                rows=run(999,kappa,method,lr)
                scores.append((rows[-1]['loss'],lr))
                tuning.append(dict(kappa=kappa,method=method,lr=lr,loss=rows[-1]['loss']))
            chosen=min(scores)[1]
            for seed in [17,29,43]:
                rows=run(seed,kappa,method,chosen)
                runs.append(dict(kappa=kappa,method=method,lr=chosen,seed=seed,rows=rows))
            print('matrix',kappa,method,'lr',chosen,flush=True)

    rates=[];max_violation=-float('inf')
    for seed in [17,29,43]:
        for T in [50,100,200,400,800,1600]:
            a,b,w=problem(seed,10)
            delta,_=value_grad(a,b,w);eta=math.sqrt(2*delta/(12*T))
            nuclear=[]
            for t in range(T):
                f,g=value_grad(a,b,w);q=polar(g)
                ng=float(torch.linalg.svdvals(g).sum());nuclear.append(ng)
                w1=w-eta*q;f1,_=value_grad(a,b,w1)
                max_violation=max(max_violation,f1-(f-eta*ng+.5*12*eta**2))
                w=w1
            bound=delta/(eta*T)+12*eta/2
            rates.append(dict(seed=seed,T=T,eta=eta,mean_grad_nuclear=float(np.mean(nuclear)),bound=bound))

    rng=torch.Generator().manual_seed(2026)
    u,_=torch.linalg.qr(torch.randn(64,32,generator=rng))
    v,_=torch.linalg.qr(torch.randn(32,32,generator=rng))
    spectrum=torch.logspace(0,-3,32)
    x=(u*spectrum)@v.T
    q=polar(x)
    ns=[]
    for k in [1,3,5,8]:
        d=ns_quintic(x,k)
        for _ in range(5): ns_quintic(x,k)
        times=[]
        for _ in range(50):
            st=time.perf_counter(); ns_quintic(x,k); times.append(time.perf_counter()-st)
        ns.append(dict(k=k,singular_values=torch.linalg.svdvals(d).tolist(),
                       relative_f_error=float((d-q).norm()/q.norm()),
                       spectral_error=float(torch.linalg.matrix_norm(d-q,ord=2)),
                       alignment_ratio=float((x*d).sum()/torch.linalg.svdvals(x).sum()),
                       median_us=float(np.median(times)*1e6)))
    times=[]
    for _ in range(50):
        st=time.perf_counter();polar(x);times.append(time.perf_counter()-st)
    # Mathematical checks, including zero and rank-deficient inputs.
    checks=[]
    for z in [torch.zeros(5,3),torch.randn(5,3,generator=rng),torch.diag(torch.tensor([3.,0.,0.]))]:
        p=polar(z)
        err=abs(float((z*p).sum()-torch.linalg.svdvals(z).sum()))
        checks.append(err)
        assert err < 1e-10
        assert float(torch.linalg.matrix_norm(p,ord=2)) <= 1+1e-10
    assert max_violation<1e-10
    assert all(r['mean_grad_nuclear']<=r['bound']+1e-10 for r in rates)
    payload=dict(tuning=tuning,runs=runs,rates=rates,ns=ns,input_spectrum=spectrum.tolist(),
                 svd_median_us=float(np.median(times)*1e6),
                 checks=dict(polar_identity_errors=checks,max_descent_violation=max_violation),
                 dtype='float64',threads=1)
    (OUT/'matrix.json').write_text(json.dumps(payload,indent=2))
    print('matrix experiments and mathematical checks passed',flush=True)

if __name__=='__main__':main()
