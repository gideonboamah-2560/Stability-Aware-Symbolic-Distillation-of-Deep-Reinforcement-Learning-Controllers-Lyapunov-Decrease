"""Out-of-sample confirmation on five FRESH teachers (seeds 5-9), trained after every design choice was fixed.
Nothing is selected on these seeds: lambda_1 = 0.01, lambda_stab = 10 and the lambda_r chosen by rule (iv) on
seeds 0-4 (read from results/test2.json) are applied unchanged.
usage: python3 fresh.py <seed>"""
import numpy as np, json, sys, time, torch
from stable_baselines3 import SAC
import distill as D
from sim import teacher_fn
from protocol import evaluate, summary, validation
from cegis import run as cegis_run, lin_gains
from certify import lmi_ok
import certify2 as C2
from experiment import viol


def cert_info(w):
    r = C2.certify(w); mu = lmi_ok(*[float(x) for x in lin_gains(torch.tensor(np.asarray(w, float)))])[1]
    return dict(cert=r["frac"], status=r["status"], mu=mu, falsify=C2.falsify(w, r["c_cert"]))


def main(seed):
    LAM_R = json.load(open("results/test2.json"))["LAM_R"]
    T = teacher_fn(SAC.load(f"models/sac_seed{seed}")); out = dict(seed=seed, lam_r=LAM_R)
    vr, vs = validation(T); ev = evaluate(T)
    out["Teacher (SAC)"] = dict(val_ret=vr, val_succ=vs, viol=viol(T), test=summary(ev), cond=ev["cond"])
    import os
    pc = f"results/fresh_plain_s{seed}.json"
    if os.path.exists(pc): plain = D.Symbolic(np.array(json.load(open(pc))["w"]))
    else: plain = D.dagger(T, "sym", lam_stab=0.0, lam1=1e-2, steps=800, seed=seed); json.dump(dict(w=plain.w.tolist()), open(pc, "w"))
    hist = cegis_run(seed, lam_r=LAM_R, log=lambda *a: None)      # builds + caches the stability-aware DAgger data
    z = np.load(f"results/dagger_s{seed}.npz"); stable = D.Symbolic(z["w"]); cert = D.Symbolic(np.array(hist[-1]["w"]))
    for name, pol in [("Symbolic-plain", plain), ("Symbolic-stable", stable), ("Symbolic-certified", cert)]:
        vr, vs = validation(pol); ev = evaluate(pol)
        out[name] = dict(val_ret=vr, val_succ=vs, viol=viol(pol), nnz=pol.nnz(), w=pol.w.tolist(), test=summary(ev), cond=ev["cond"], **cert_info(pol.w))
    out["rounds"] = len(hist); out["hist"] = [{k: h[k] for k in ("round", "frac", "cex", "nnz", "val_succ")} for h in hist]
    return out


if __name__ == "__main__":
    s = int(sys.argv[1]); t = time.time(); r = main(s); json.dump(r, open(f"results/fresh_s{s}.json", "w"))
    print(f"seed {s}: " + " | ".join(f"{n.split('-')[-1]} cert {100*r[n]['cert']:.1f}% mu {r[n]['mu']:+.4f} robust {100*r[n]['test']['robust']:.1f}%"
                                   for n in ["Symbolic-plain", "Symbolic-stable", "Symbolic-certified"]) + f" | rounds {r['rounds']} [{time.time()-t:.0f}s]", flush=True)
