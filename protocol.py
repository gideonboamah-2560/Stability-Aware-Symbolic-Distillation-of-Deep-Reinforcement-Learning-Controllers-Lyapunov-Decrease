"""Shared TEST protocol (identical to test_stage.py / eval_cert.py): 22 conditions on 100 test starts
(seed 2026), common random stream (seed 99), optional 61x61 region-of-attraction grid."""
import numpy as np
from sim import rollout, init_states, success, WMAX, M, L

CONDS = [("nominal", {})] + [(f"mass x{k}", dict(m=k)) for k in [0.5, 0.75, 1.25, 1.5, 2.0]] \
    + [(f"length x{k}", dict(l=k)) for k in [0.7, 0.85, 1.15, 1.3, 1.5]] \
    + [(f"noise {k}", dict(obs_noise=k)) for k in [0.02, 0.05, 0.1, 0.2]] \
    + [(f"push {k}", dict(push=k)) for k in [2.0, 4.0, 6.0]] \
    + [(f"umax {k}", dict(umax=k)) for k in [1.8, 1.6, 1.4, 1.2]]


def du(o):
    return float(np.abs(np.diff(o["u"], axis=0)).mean())


def evaluate(pol, roa=True):
    tth, tw = init_states(100, 2026)
    d = dict(cond={})
    for cname, kw in CONDS:
        kw = dict(kw); g = dict(m=M * kw.pop("m", 1), l=L * kw.pop("l", 1))
        o = rollout(pol, tth, tw, rng=np.random.default_rng(99), **g, **kw)
        d["cond"][cname] = dict(ret=o["ret"].tolist(), succ=success(o).astype(int).tolist(), du=du(o))
    if roa:
        rth, rw = np.meshgrid(np.linspace(-np.pi, np.pi, 61), np.linspace(-WMAX, WMAX, 61))
        o = rollout(pol, rth.ravel(), rw.ravel(), T=300)
        d["roa"] = success(o).astype(int).tolist()
    return d


def summary(d):
    """nominal return/success, robust success (mean over 22 conditions), nominal |du|."""
    c = d["cond"]
    return dict(ret=float(np.mean(c["nominal"]["ret"])), succ=float(np.mean(c["nominal"]["succ"])),
                robust=float(np.mean([np.mean(c[k]["succ"]) for k, _ in CONDS])), du=c["nominal"]["du"],
                roa=float(np.mean(d["roa"])) if "roa" in d else None)


def validation(pol):
    from sim import rollout as ro
    vth, vw = init_states(100, 777); o = ro(pol, vth, vw)
    return float(o["ret"].mean()), float(success(o).mean())
