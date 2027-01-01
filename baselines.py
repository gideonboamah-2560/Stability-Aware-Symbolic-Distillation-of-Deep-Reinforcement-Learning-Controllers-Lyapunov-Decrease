"""Stronger baselines, all evaluated with the shared TEST protocol (protocol.py).

  energy   Energy-based swing-up (Astrom & Furuta) + saturated LQR inside its certified level set.
           Hand-designed, teacher-free; gain k_E chosen on VALIDATION (largest return s.t. success >= 95%).
  viper    VIPER: DAgger into CART trees with Q-weighted samples, weight = max_a Q(s,a) - min_a Q(s,a)
           from the SAC critic (21-action grid); per size the iteration with the best validation return
           is kept (VIPER's own selection); size by rule (iii).
  gp       Generic symbolic regression (gplearn) on the same 40,000 teacher-labelled DAgger states,
           primitives {+, -, x} over (cos t, sin t, tdot/8); parsimony chosen on a teacher-0 pilot by rule (i).

Certification: energy -> its stabilising part is the saturated LQR law (certified by certify2);
gp -> full certify2 (generic expressions); trees are piecewise constant and not differentiable, so only
an upper bound on any certifiable level is given: the lowest V at which a genuine counterexample is found.
usage: python3 baselines.py energy | viper <seed> | gp_pilot | gp <seed>
"""
import numpy as np, json, sys, time, torch
from sklearn.tree import DecisionTreeRegressor
from stable_baselines3 import SAC
from common import V_np, P, K, UMAX, WMAX, G, M, L
import distill as D
from sim import rollout, teacher_fn, init_states, success
from protocol import evaluate, summary, validation
import certify2 as C2
torch.set_num_threads(1)


def cex_upper_bound(pol, n=400_000, seed=0):
    """Lowest V at which the decrease condition fails, over n uniform samples of D and 200 small level sets."""
    rng = np.random.default_rng(seed); X = D.sample_D(n, rng)
    Lc = np.linalg.cholesky(np.linalg.inv(P)); ang = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    rings = [((Lc @ np.stack([np.cos(ang), np.sin(ang)])) * np.sqrt(v)).T for v in np.geomspace(1e-6 * D.C, D.C, 200)]
    X = np.concatenate([X] + rings)
    obs = np.stack([np.cos(X[:, 0]), np.sin(X[:, 0]), X[:, 1]], 1)
    bad = D.lyap_violation(X[:, 0], X[:, 1], pol(obs)); V = V_np(X[:, 0], X[:, 1])
    return float(V[bad].min() / D.C) if bad.any() else 1.0


# ---------------------------------------------------------------- energy-based swing-up + LQR
C_SW = None
class Energy:
    """u = sat2(k_E * (-E) * sign(thdot)) while V > c_sw; saturated LQR once V <= c_sw.
    E = J/2 thdot^2 + (mgl/2)(cos t - 1), J = ml^2/3, so E = 0 at upright rest."""
    def __init__(self, kE, c_sw): self.kE, self.c_sw = kE, c_sw
    def __call__(self, obs):
        th = np.arctan2(obs[:, 1], obs[:, 0]); w = obs[:, 2]
        E = 0.5 * (M * L**2 / 3) * w**2 + 0.5 * M * G * L * (np.cos(th) - 1)
        sw = np.where(w >= 0, 1.0, -1.0)
        u_e = np.clip(self.kE * (-E) * sw, -UMAX, UMAX)
        u_l = np.clip(-(K[0, 0] * th + K[0, 1] * w), -UMAX, UMAX)
        return np.where(V_np(th, w) <= self.c_sw, u_l, u_e)


def run_energy():
    lqr = C2.certify("lqr"); c_sw = lqr["c_cert"]
    grid = [0.25, 0.5, 1, 2, 4, 8, 16, 32]; val = {}
    for k in grid: val[k] = validation(Energy(k, c_sw))
    ok = [k for k in grid if val[k][1] >= 0.95]
    kE = max(ok, key=lambda k: val[k][0]) if ok else max(grid, key=lambda k: val[k][1])
    ev = evaluate(Energy(kE, c_sw))
    return dict(kE=kE, c_sw=c_sw, cert=lqr["frac"], val={str(k): v for k, v in val.items()}, test=summary(ev), cond=ev["cond"], roa=ev["roa"])


# ---------------------------------------------------------------- VIPER with Q-weighting
class Tree:
    def __init__(self, m): self.m = m
    def __call__(self, obs): return self.m.predict(obs)


def q_weights(model, obs):
    acts = np.linspace(-UMAX, UMAX, 21); out = []
    with torch.no_grad():
        o = torch.tensor(obs, dtype=torch.float32)
        for a in acts:
            q1, q2 = model.critic(o, torch.full((len(obs), 1), a, dtype=torch.float32))
            out.append(torch.min(q1, q2).squeeze(1).numpy())
    Q = np.stack(out, 1); return Q.max(1) - Q.min(1)


def viper_size(model, T, seed, leaves):
    rng = np.random.default_rng(1000 + seed); O, A, Wt, best, st = [], [], [], (-np.inf, None), None
    for it in range(10):
        th0, thd0 = rng.uniform(-np.pi, np.pi, 20), rng.uniform(-1, 1, 20)
        out = rollout(T if it == 0 else st, th0, thd0, rng=rng)
        th, thd = out["th"].ravel(), out["thd"].ravel(); obs = np.stack([np.cos(th), np.sin(th), thd], 1)
        O.append(obs); A.append(T(obs)); Wt.append(q_weights(model, obs))
        m = DecisionTreeRegressor(max_leaf_nodes=leaves, random_state=seed)
        m.fit(np.concatenate(O), np.concatenate(A), sample_weight=np.concatenate(Wt) + 1e-8); st = Tree(m)
        vr, vs = validation(st)
        if vr > best[0]: best = (vr, st, vs, it)
    return best


def run_viper(seed):
    model = SAC.load(f"models/sac_seed{seed}"); T = teacher_fn(model); res = {}
    for lv in [8, 16, 32, 64, 128]: res[lv] = viper_size(model, T, seed, lv)
    ref = res[128][0]; lv = next(l for l in [8, 16, 32, 64, 128] if res[l][0] >= ref - 0.05 * abs(ref))
    vr, st, vs, it = res[lv]; ev = evaluate(st)
    return dict(seed=seed, leaves=lv, best_iter=it, val_ret=vr, val_succ=vs, sweep={str(l): res[l][0] for l in res},
                cert_upper=cex_upper_bound(st), test=summary(ev), cond=ev["cond"], roa=ev["roa"])


# ---------------------------------------------------------------- generic symbolic regression (gplearn)
def gp_callable(program):
    prog = list(program.program)
    def f(c, s, z):
        X = [c, s, z]
        def ev(i):                       # evaluates the prefix-order subtree starting at node i
            node = prog[i]
            if not hasattr(node, "arity"):
                return (X[node] if isinstance(node, (int, np.integer)) else float(node)), i + 1
            a, j = ev(i + 1); b, k = ev(j)
            if node.name == "add": return a + b, k
            if node.name == "sub": return a - b, k
            if node.name == "mul": return a * b, k
            raise ValueError(node.name)
        val, end = ev(0); assert end == len(prog)
        return val
    return f


class GP:
    def __init__(self, f): self.f = f
    def __call__(self, obs):
        v = self.f(obs[:, 0], obs[:, 1], obs[:, 2] / WMAX)
        return np.clip(np.broadcast_to(np.asarray(v, float), (len(obs),)), -UMAX, UMAX)


def fit_gp(seed, parsimony):
    from gplearn.genetic import SymbolicRegressor
    z = np.load(f"results/dagger_s{seed}.npz"); S, A = z["S"], z["A"]
    rng = np.random.default_rng(seed); idx = rng.choice(len(S), 10_000, replace=False)
    X = np.stack([np.cos(S[idx, 0]), np.sin(S[idx, 0]), S[idx, 1] / WMAX], 1)
    m = SymbolicRegressor(population_size=1000, generations=20, function_set=("add", "sub", "mul"),
                          parsimony_coefficient=parsimony, metric="mse", random_state=seed, n_jobs=1)
    m.fit(X, np.clip(A[idx], -UMAX, UMAX)); return m._program


def gp_dagger(seed, parsimony, n_iter=10, n_eps=20, n_fit=10_000):
    """Symbolic regression inside the same DAgger loop as every other student (teacher rollouts first, then
    the current GP student's rollouts, all labelled by the teacher). Like VIPER, the iteration with the best
    validation return is kept."""
    from gplearn.genetic import SymbolicRegressor
    T = teacher_fn(SAC.load(f"models/sac_seed{seed}")); rng = np.random.default_rng(1000 + seed)
    X_all, A_all, st, best = [], [], None, (-np.inf, None, None, None)
    for it in range(n_iter):
        th0, thd0 = rng.uniform(-np.pi, np.pi, n_eps), rng.uniform(-1, 1, n_eps)
        out = rollout(T if it == 0 else st, th0, thd0, rng=rng)
        th, thd = out["th"].ravel(), out["thd"].ravel(); obs = np.stack([np.cos(th), np.sin(th), thd], 1)
        X_all.append(np.stack([obs[:, 0], obs[:, 1], obs[:, 2] / WMAX], 1)); A_all.append(np.clip(T(obs), -UMAX, UMAX))
        X, A = np.concatenate(X_all), np.concatenate(A_all); idx = rng.choice(len(X), min(n_fit, len(X)), replace=False)
        m = SymbolicRegressor(population_size=1000, generations=20, function_set=("add", "sub", "mul"),
                              parsimony_coefficient=parsimony, metric="mse", random_state=seed, n_jobs=1).fit(X[idx], A[idx])
        st = GP(gp_callable(m._program)); vr, vs = validation(st)
        if vr > best[0]: best = (vr, m._program, vs, it)
    return best


def run_gp_dagger(seed, parsimony):
    vr, prog, vs, it = gp_dagger(seed, parsimony); f = gp_callable(prog); pol = GP(f)
    ev = evaluate(pol); cert = C2.certify(f)
    return dict(seed=seed, parsimony=parsimony, best_iter=it, program=str(prog), length=int(prog.length_), val_ret=vr, val_succ=vs,
                cert=cert["frac"], cert_status=cert["status"], falsify=C2.falsify(f, cert["c_cert"]),
                cert_upper=cex_upper_bound(pol), test=summary(ev), cond=ev["cond"], roa=ev["roa"])


def run_gp(seed, parsimony):
    prog = fit_gp(seed, parsimony); f = gp_callable(prog); pol = GP(f)
    vr, vs = validation(pol); ev = evaluate(pol); cert = C2.certify(f)
    return dict(seed=seed, parsimony=parsimony, program=str(prog), length=int(prog.length_), val_ret=vr, val_succ=vs,
                cert=cert["frac"], cert_status=cert["status"], cert_cex=len(cert["cex"]),
                cert_upper=cex_upper_bound(pol), test=summary(ev), cond=ev["cond"], roa=ev["roa"])


if __name__ == "__main__":
    what = sys.argv[1]; t = time.time()
    if what == "energy":
        r = run_energy(); json.dump(r, open("results/base_energy.json", "w"))
        print(f"energy: k_E={r['kE']} cert={100*r['cert']:.1f}% val={r['val']} robust={100*r['test']['robust']:.1f}% ret={r['test']['ret']:.1f}")
    elif what == "viper":
        s = int(sys.argv[2]); r = run_viper(s); json.dump(r, open(f"results/base_viper_s{s}.json", "w"))
        print(f"viper s{s}: leaves={r['leaves']} iter={r['best_iter']} val_succ={r['val_succ']:.2f} cert_upper={r['cert_upper']:.2e} robust={100*r['test']['robust']:.1f}% ret={r['test']['ret']:.1f}")
    elif what == "gp_pilot":
        out = {}
        for p in [1e-4, 1e-3, 1e-2]:
            prog = fit_gp(0, p); vr, vs = validation(GP(gp_callable(prog)))
            out[str(p)] = dict(val_ret=vr, val_succ=vs, length=int(prog.length_), program=str(prog)); print(p, out[str(p)], flush=True)
        ref = out["0.0001"]["val_ret"]; ok = [p for p in [1e-4, 1e-3, 1e-2] if out[str(p)]["val_ret"] >= ref - 0.05 * abs(ref)]
        out["selected"] = max(ok); json.dump(out, open("results/base_gp_pilot.json", "w")); print("selected parsimony", max(ok))
    elif what == "gp":
        s = int(sys.argv[2]); p = json.load(open("results/base_gp_pilot.json"))["selected"]
        r = run_gp(s, p); json.dump(r, open(f"results/base_gp_s{s}.json", "w"))
        print(f"gp s{s}: len={r['length']} val_succ={r['val_succ']:.2f} cert={100*r['cert']:.2f}% ({r['cert_status']}) upper={r['cert_upper']:.2e} robust={100*r['test']['robust']:.1f}% ret={r['test']['ret']:.1f}")
    elif what == "gpd_pilot":
        out = {}
        for p in [1e-4, 1e-3]:
            vr, prog, vs, it = gp_dagger(0, p); out[str(p)] = dict(val_ret=vr, val_succ=vs, length=int(prog.length_), best_iter=it); print(p, out[str(p)], flush=True)
        ref = out["0.0001"]["val_ret"]; ok = [p for p in [1e-4, 1e-3] if out[str(p)]["val_ret"] >= ref - 0.05 * abs(ref)]
        out["selected"] = max(ok); json.dump(out, open("results/base_gpd_pilot.json", "w")); print("selected parsimony", max(ok))
    elif what == "gpd":
        s = int(sys.argv[2]); p = json.load(open("results/base_gpd_pilot.json"))["selected"]
        r = run_gp_dagger(s, p); json.dump(r, open(f"results/base_gpd_s{s}.json", "w"))
        print(f"gpd s{s}: len={r['length']} iter={r['best_iter']} val_succ={r['val_succ']:.2f} cert={100*r['cert']:.2f}% ({r['cert_status']}) upper={r['cert_upper']:.2e} robust={100*r['test']['robust']:.1f}% ret={r['test']['ret']:.1f}")
    print(f"[{time.time()-t:.0f}s]", flush=True)
