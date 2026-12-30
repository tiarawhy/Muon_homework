"""Small, explicit Muon implementation for this coursework.

The quintic coefficients and shape scaling follow KellerJordan/Muon.
This independent educational implementation uses FP32 (FP64 in matrix tests),
not BF16, and is not a distributed optimizer. See README for attribution.
"""
import torch


def polar(x):
    """Partial polar factor; numerical null singular values map to zero."""
    u, s, vh = torch.linalg.svd(x, full_matrices=False)
    tol = max(x.shape) * torch.finfo(x.dtype).eps * s.max()
    return (u * (s > tol).to(x.dtype)) @ vh


def ns_quintic(x, steps=5):
    if x.ndim != 2:
        raise ValueError("Muon expects a matrix")
    transposed = x.shape[0] > x.shape[1]
    z = x.T if transposed else x
    z = z / (torch.linalg.vector_norm(z) + 1e-7)
    for _ in range(steps):
        a = z @ z.T
        z = 3.4445 * z + (-4.7750 * a + 2.0315 * (a @ a)) @ z
    return z.T if transposed else z


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.015, beta=0.95, ns_steps=5,
                 nesterov=True, weight_decay=0.0, recipe="Muon", beta2=0.95):
        if recipe not in {"Muon", "Moonlight", "NorMuon", "KimiBase", "MuonClip"}:
            raise ValueError(f"Unknown Muon recipe {recipe}")
        super().__init__(params, dict(lr=lr, beta=beta, ns_steps=ns_steps,
                                    nesterov=nesterov, weight_decay=weight_decay,
                                    recipe=recipe, beta2=beta2))
        self.direction_observer = None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                if p.ndim != 2 or p.grad.is_sparse:
                    raise ValueError('Use dense two-dimensional hidden weights')
                state = self.state[p]
                if 'momentum' not in state:
                    state['momentum'] = torch.zeros_like(p)
                m = state['momentum']
                g = p.grad
                beta = group['beta']
                recipe = group.get("recipe", "Muon")
                if recipe in {"KimiBase", "MuonClip"}:
                    m.mul_(beta).add_(g)
                    direction = m
                else:
                    m.mul_(beta).add_(g, alpha=1-beta)
                    direction = beta*m + (1-beta)*g if group['nesterov'] else m
                q = ns_quintic(direction, group['ns_steps'])
                if self.direction_observer is not None:
                    self.direction_observer(p, direction, q)
                if recipe == "NorMuon":
                    if "row_variance" not in state:
                        state["row_variance"] = torch.zeros_like(q[:, :1])
                    q = normuon_rows(q, state["row_variance"], group["beta2"])
                if recipe in {"Moonlight", "KimiBase", "MuonClip"}:
                    scale = 0.2 * max(p.shape) ** 0.5
                else:
                    scale = max(1.0, p.shape[0]/p.shape[1]) ** 0.5
                p.mul_(1-group['lr']*group['weight_decay'])
                p.add_(q, alpha=-group['lr']*scale)
        return loss


def normuon_rows(q, variance, beta2):
    """Repository convention: rescale each row, then restore the block norm."""
    old_norm = torch.linalg.vector_norm(q)
    variance.lerp_(q.square().mean(dim=1, keepdim=True), 1 - beta2)
    adjusted = q / (variance.sqrt() + 1e-10)
    return adjusted * (old_norm / (torch.linalg.vector_norm(adjusted) + 1e-10))


def split_parameters(model):
    hidden, auxiliary = [], []
    for name, p in model.named_parameters():
        target = hidden if name.startswith('blocks.') and p.ndim == 2 else auxiliary
        target.append(p)
    ids = [id(p) for p in hidden+auxiliary]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    return hidden, auxiliary
