"""Ablation of certificate-guided distillation (seeds 0-4, cached DAgger data from the stability-aware run).
Every variant uses the same stopping rule as the method: stop when >= 95% of D is certified,
when the verifier finds no counterexample, or after 5 fits.

  abs           absolute penalty (Eq. 4), lambda_stab = 10, no counterexamples  (= Symbolic-stable)
  abs+cex10     absolute penalty, lambda_stab = 10,  + counterexample feedback
  abs+cex100    absolute penalty, lambda_stab = 100, + counterexample feedback
  ratio         ratio penalty (Eq. 5), lambda_r = 100, single fit, no counterexamples
  ratio+rand    ratio penalty + per round as many UNIFORM samples of D as the method adds counterexample states
  full          ratio penalty + counterexample feedback (= Symbolic-certified, recomputed here)
usage: python3 ablation.py <variant> <seed>
"""
import numpy as np, json, sys, time, torch
import distill as D
from common import V_np
from cegis import fit_cert, lin_gains
from certify import lmi_ok
from certify2 import certify
from protocol import evaluate, summary, validation

LAM_R = 100.0


def augment_cex(cert, Xi, rng):
    cx = cert["cex"][:, :2]
    jit = np.concatenate([cx + rng.normal(0, 1, cx.shape) * np.array([2e-3, 2e-2]) for _ in range(20)])
    jit = jit[(V_np(jit[:, 0], jit[:, 1]) <= D.C) & (V_np(jit[:, 0], jit[:, 1]) > 1e-9)]
    return np.concatenate([Xi, cx, jit])


def augment_rand(cert, Xi, rng):
    cx = cert["cex"][:, :2]                      # count what the method would have added this round
    jit = np.concatenate([cx + rng.normal(0, 1, cx.shape) * np.array([2e-3, 2e-2]) for _ in range(20)])
    n = len(cx) + int(((V_np(jit[:, 0], jit[:, 1]) <= D.C) & (V_np(jit[:, 0], jit[:, 1]) > 1e-9)).sum())
    return np.concatenate([Xi, D.sample_D(n, rng)])


VARIANTS = {
    "abs":        dict(fit=lambda S, A, X, s: D.fit_symbolic(S, A, 10.0, 1e-2, X, seed=s, steps=800), aug=None),
    "abs+cex10":  dict(fit=lambda S, A, X, s: D.fit_symbolic(S, A, 10.0, 1e-2, X, seed=s, steps=800), aug=augment_cex),
    "abs+cex100": dict(fit=lambda S, A, X, s: D.fit_symbolic(S, A, 100.0, 1e-2, X, seed=s, steps=800), aug=augment_cex),
    "ratio":      dict(fit=lambda S, A, X, s: fit_cert(S, A, X, lam_r=LAM_R, seed=s), aug=None),
    "ratio+rand": dict(fit=lambda S, A, X, s: fit_cert(S, A, X, lam_r=LAM_R, seed=s), aug=augment_rand),
    "full":       dict(fit=lambda S, A, X, s: fit_cert(S, A, X, lam_r=LAM_R, seed=s), aug=augment_cex),
}


def run(variant, seed, rounds=5, target=0.95):
    v = VARIANTS[variant]; z = np.load(f"results/dagger_s{seed}.npz"); S, A, Xi = z["S"], z["A"], z["D"]
    rng = np.random.default_rng(7 + seed); hist = []
    for r in range(rounds):
        w = np.asarray(v["fit"](S, A, Xi, seed), dtype=float); cert = certify(w)
        mu = lmi_ok(*[float(x) for x in lin_gains(torch.tensor(w))])[1]
        hist.append(dict(round=r, frac=cert["frac"], cex=len(cert["cex"]), mu=mu, nnz=int((w != 0).sum()), xi=len(Xi), w=w.tolist()))
        if v["aug"] is None or cert["frac"] >= target or len(cert["cex"]) == 0: break
        Xi = v["aug"](cert, Xi, rng)
    w = np.array(hist[-1]["w"]); pol = D.Symbolic(w)
    vr, vs = validation(pol); ev = evaluate(pol, roa=False)
    return dict(variant=variant, seed=seed, hist=hist, val_ret=vr, val_succ=vs, test=summary(ev), cond=ev["cond"])


if __name__ == "__main__":
    var, s = sys.argv[1], int(sys.argv[2]); t = time.time(); out = run(var, s)
    json.dump(out, open(f"results/abl_{var}_s{s}.json", "w"))
    h = out["hist"]
    print(f"{var:11s} seed {s}: certified {100*h[-1]['frac']:6.2f}% after {len(h)} fit(s) | mu {h[-1]['mu']:+.5f} | "
          f"val succ {out['val_succ']:.2f} | test robust {100*out['test']['robust']:.1f}% ret {out['test']['ret']:.1f} [{time.time()-t:.0f}s]", flush=True)
