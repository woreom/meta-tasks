"""Three ways to train: no auxiliary objective, the Meta-Task slot, the conventional weighted sum.

All of them take the gradients g_T of the learner's loss and g_M of the auxiliary loss at the SAME iterate
(as in Algorithm 1). What differs is only how g_M reaches the encoder:

  slot:  theta <- theta - Adam_T(g_T; alpha) - Adam_M(g_M; lambda)      two separate optimiser states
  sum:   theta <- theta - Adam_T(g_T + w * g_M; alpha)                  one optimiser state

The head (phi) has its own Adam on g_M in both cases, with the same learning rate.
"""
import torch
import torch.nn.functional as F


class Trainer:
    def __init__(self, encoder, learner, objective, attach, w, alpha, lam, head_lr, way, shot, eps_aux=1e-8):
        if attach not in ("none", "slot", "sum"):
            raise ValueError(attach)
        if (attach == "none") != (objective is None) or (attach == "sum") != (w is not None):
            raise ValueError("inconsistent arm")
        self.enc, self.learner, self.obj = encoder, learner, objective
        self.attach, self.w, self.way, self.shot = attach, w, way, shot
        self.theta = list(encoder.parameters())
        self.learn = list(learner.parameters())
        self.phi = list(objective.head.parameters()) if objective is not None else []
        adam = lambda p, lr, eps=1e-8: torch.optim.Adam(p, lr=lr, eps=eps, weight_decay=0)
        self.opt = adam(self.theta + self.learn, alpha)
        self.opt_head = adam(self.phi, head_lr, eps_aux) if self.phi else None
        self.opt_aux = adam(self.theta, lam, eps_aux) if attach == "slot" else None
        self.lam = lam

    def optimizers(self):
        return [o for o in (self.opt, self.opt_aux, self.opt_head) if o is not None]

    def _losses(self, x, y_base, y_query, gen):
        self.enc.train()
        if self.obj is not None:
            self.obj.head.train()
        h = self.enc(x)
        logits = self.learner.logits(h.flatten(1), self.way, self.shot)
        j_t = F.cross_entropy(logits, y_query)
        j_m = self.obj.loss(self.enc, h, x, y_base, gen) if self.obj is not None else None
        return j_t, j_m, logits

    def gradients(self, x, y_base, y_query, gen, split=False):
        """theta: gradient handed to the learner's optimiser; theta_aux: gradient handed to the slot's."""
        j_t, j_m, logits = self._losses(x, y_base, y_query, gen)
        out = {"J_T": j_t.detach(), "acc": (logits.argmax(1) == y_query).float().mean().detach(), "J_M": None,
               "theta_aux": None, "phi": []}
        n, k = len(self.theta), len(self.learn)
        if self.attach == "none":
            g = torch.autograd.grad(j_t, self.theta + self.learn)
            out.update(theta=g[:n], learn=g[n:])
            return out
        out["J_M"] = j_m.detach()
        if self.attach == "slot" or split:
            g = torch.autograd.grad(j_t, self.theta + self.learn, retain_graph=True)
            a = torch.autograd.grad(j_m, self.theta + self.phi)
            out.update(g_T=g[:n], g_M=a[:n], learn=g[n:], phi=list(a[n:]))
            if self.attach == "slot":
                out.update(theta=g[:n], theta_aux=a[:n])
            else:
                out.update(theta=[u + self.w * v for u, v in zip(g[:n], a[:n])])
            return out
        g = torch.autograd.grad(j_t + self.w * j_m, self.theta + self.learn + self.phi)
        # the head always receives the plain gradient of J_M, so only the route to theta differs
        out.update(theta=g[:n], learn=g[n:n + k], phi=[v / self.w for v in g[n + k:]])
        return out

    @staticmethod
    def _apply(opt, params, grads):
        for p, g in zip(params, grads):
            p.grad = g
        opt.step()
        for p in params:
            p.grad = None

    def step(self, x, y_base, y_query, gen, diagnostics=False):
        g = self.gradients(x, y_base, y_query, gen, split=diagnostics)
        snap = lambda: [p.detach().clone() for p in self.theta]
        t0 = snap() if diagnostics else None
        self._apply(self.opt, self.theta + self.learn, list(g["theta"]) + list(g["learn"]))
        t1 = snap() if diagnostics else None
        if g["theta_aux"] is not None:
            self._apply(self.opt_aux, self.theta, g["theta_aux"])
        if self.phi:
            self._apply(self.opt_head, self.phi, g["phi"])
        out = {"J_T": g["J_T"], "J_M": g["J_M"], "acc": g["acc"]}
        if diagnostics:
            rms = lambda a, b: (sum(float(((u - v).double() ** 2).sum()) for u, v in zip(a, b))
                                / sum(u.numel() for u in a)) ** 0.5
            norm = lambda v: sum(float((u.double() ** 2).sum()) for u in v) ** 0.5
            out["learner_step_rms"] = rms(t1, t0)
            if "g_T" in g:
                out["norm_g_T"], out["norm_g_M"] = norm(g["g_T"]), norm(g["g_M"])
            if g["theta_aux"] is not None:
                t2 = snap()
                out["aux_step_rms"] = rms(t2, t1)
                # measured from the optimiser state, not from a difference of float32 weights
                out["aux_step_max"] = self._aux_step_max()
            out = {k: (float(v) if torch.is_tensor(v) else v) for k, v in out.items()}
        return out

    def _aux_step_max(self):
        grp, best = self.opt_aux.param_groups[0], 0.0
        b1, b2 = grp["betas"]
        for p in self.theta:
            s = self.opt_aux.state[p]
            t = int(s["step"])
            m = s["exp_avg"].double() / (1 - b1 ** t)
            v = s["exp_avg_sq"].double() / (1 - b2 ** t)
            best = max(best, float((grp["lr"] * m / (v.sqrt() + grp["eps"])).abs().max()))
        return best
