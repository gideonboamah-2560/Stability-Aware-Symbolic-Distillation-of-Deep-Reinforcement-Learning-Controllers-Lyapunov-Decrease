"""Summaries for the second revision: stronger baselines, fresh seeds 5-9 and the ablation.
Writes results/report3.json. Pairing for Wilcoxon tests: (seed, condition) means, n = 110,
as in the main comparisons; the teacher-free energy controller is paired with each seed's condition."""
import json, numpy as np, os
from scipy.stats import wilcoxon
from protocol import CONDS
CN = [c for c, _ in CONDS]; S = range(5)
R = json.load(open("results/test2.json")); out = {}


def per_cond(cond): return np.array([np.mean(cond[c]["succ"]) for c in CN]), np.array([np.mean(cond[c]["ret"]) for c in CN])


def test(x, y):
    d = x - y; p = wilcoxon(x, y).pvalue if np.any(d != 0) else 1.0
    return dict(mean_diff=float(d.mean()), wins=int((d > 0).sum()), losses=int((d < 0).sum()), p=float(p))


cert_s = {s: per_cond(R["data"][f"{s}/Symbolic-certified"]["cond"]) for s in S}

# ---------------- baselines ----------------
E = json.load(open("results/base_energy.json")); es, er = per_cond(E["cond"])
V = {s: json.load(open(f"results/base_viper_s{s}.json")) for s in S}
G = {s: json.load(open(f"results/base_gpd_s{s}.json")) for s in S}
base = {}
base["Energy swing-up + LQR"] = dict(cert=[E["cert"]], ret=[E["test"]["ret"]], succ=[E["test"]["succ"]], robust=[E["test"]["robust"]],
                                     du=[E["test"]["du"]], roa=[float(np.mean(E["roa"]))], size="switched law", kE=E["kE"])
base["VIPER (Q-weighted tree)"] = dict(cert_upper=[V[s]["cert_upper"] for s in S], ret=[V[s]["test"]["ret"] for s in S], succ=[V[s]["test"]["succ"] for s in S],
                                       robust=[V[s]["test"]["robust"] for s in S], du=[V[s]["test"]["du"] for s in S], roa=[float(np.mean(V[s]["roa"])) for s in S],
                                       leaves=[V[s]["leaves"] for s in S])
base["Symbolic regression (gplearn)"] = dict(cert=[G[s]["cert"] for s in S], cert_upper=[G[s]["cert_upper"] for s in S], ret=[G[s]["test"]["ret"] for s in S],
                                             succ=[G[s]["test"]["succ"] for s in S], robust=[G[s]["test"]["robust"] for s in S], du=[G[s]["test"]["du"] for s in S],
                                             roa=[float(np.mean(G[s]["roa"])) for s in S], length=[G[s]["length"] for s in S], val_succ=[G[s]["val_succ"] for s in S])
gp_pilot = json.load(open("results/base_gpd_pilot.json"))
cx = np.concatenate([cert_s[s][0] for s in S]); cr = np.concatenate([cert_s[s][1] for s in S])
out["baselines"] = base; out["gp_parsimony"] = gp_pilot["selected"]
out["baseline_stats"] = {
    "certified vs energy [succ]": test(cx, np.tile(es, 5)), "certified vs energy [ret]": test(cr, np.tile(er, 5)),
    "certified vs viper [succ]": test(cx, np.concatenate([per_cond(V[s]["cond"])[0] for s in S])),
    "certified vs viper [ret]": test(cr, np.concatenate([per_cond(V[s]["cond"])[1] for s in S])),
    "certified vs gp [succ]": test(cx, np.concatenate([per_cond(G[s]["cond"])[0] for s in S])),
    "certified vs gp [ret]": test(cr, np.concatenate([per_cond(G[s]["cond"])[1] for s in S]))}

# ---------------- fresh seeds ----------------
F = {s: json.load(open(f"results/fresh_s{s}.json")) for s in range(5, 10)}
NM = ["Teacher (SAC)", "Symbolic-plain", "Symbolic-stable", "Symbolic-certified"]
fr = {}
for n in NM:
    d = dict(ret=[F[s][n]["test"]["ret"] for s in F], succ=[F[s][n]["test"]["succ"] for s in F], robust=[F[s][n]["test"]["robust"] for s in F],
             val_succ=[F[s][n]["val_succ"] for s in F], viol=[F[s][n]["viol"] for s in F])
    if n != "Teacher (SAC)": d.update(cert=[F[s][n]["cert"] for s in F], mu=[F[s][n]["mu"] for s in F], falsify=[F[s][n]["falsify"] for s in F], nnz=[F[s][n]["nnz"] for s in F])
    fr[n] = d
fr["rounds"] = [F[s]["rounds"] for s in F]; fr["lam_r"] = F[5]["lam_r"]
fx = {n: np.concatenate([per_cond(F[s][n]["cond"])[0] for s in F]) for n in NM}
fret = {n: np.concatenate([per_cond(F[s][n]["cond"])[1] for s in F]) for n in NM}
fr["stats"] = {"certified vs plain [succ]": test(fx["Symbolic-certified"], fx["Symbolic-plain"]),
               "certified vs stable [succ]": test(fx["Symbolic-certified"], fx["Symbolic-stable"]),
               "certified vs stable [ret]": test(fret["Symbolic-certified"], fret["Symbolic-stable"])}
out["fresh"] = fr

# ---------------- ablation ----------------
VARS = ["abs", "abs+cex10", "abs+cex100", "ratio", "ratio+rand", "full"]; ab = {}
for v in VARS:
    rs = [json.load(open(f"results/abl_{v}_s{s}.json")) for s in S]
    ab[v] = dict(cert=[r["hist"][-1]["frac"] for r in rs], mu=[r["hist"][-1]["mu"] for r in rs], fits=[len(r["hist"]) for r in rs],
                 xi=[r["hist"][-1]["xi"] for r in rs], nnz=[r["hist"][-1]["nnz"] for r in rs], val_succ=[r["val_succ"] for r in rs],
                 val_ret=[r["val_ret"] for r in rs], robust=[r["test"]["robust"] for r in rs], ret=[r["test"]["ret"] for r in rs],
                 n95=int(sum(r["hist"][-1]["frac"] >= 0.95 for r in rs)), n_mu_ok=int(sum(r["hist"][-1]["mu"] < 0 for r in rs)))
full_w = [json.load(open(f"results/abl_full_s{s}.json"))["hist"][-1]["w"] for s in S]
stored = [json.load(open(f"results/cegis_s{s}_lam100.json"))[-1]["w"] for s in S]
out["ablation"] = ab; out["ablation_full_matches_method"] = bool(all(np.allclose(a, b, atol=1e-9) for a, b in zip(full_w, stored)))
json.dump(out, open("results/report3.json", "w"), indent=1)

f = lambda v: f"{100*np.mean(v):.1f}±{100*np.std(v):.1f}"
print("BASELINES"); [print(f"  {k:32s}", {kk: (f(vv) if kk in ('cert', 'succ', 'robust', 'roa') else (np.round(vv, 6).tolist() if kk == 'cert_upper' else (f'{np.mean(vv):.1f}±{np.std(vv):.1f}' if kk == 'ret' else vv))) for kk, vv in d.items() if kk != 'du'}) for k, d in base.items()]
for k, v in out["baseline_stats"].items(): print(f"  {k:30s} {v['mean_diff']*(100 if 'succ' in k else 1):+.1f} {v['wins']}/{v['losses']} p={v['p']:.2e}")
print("FRESH  lam_r", fr["lam_r"], "rounds", fr["rounds"])
for n in NM: print(f"  {n:20s} cert {f(fr[n]['cert']) if 'cert' in fr[n] else '-':>11s} robust {f(fr[n]['robust'])} nominal {f(fr[n]['succ'])} ret {np.mean(fr[n]['ret']):.1f}±{np.std(fr[n]['ret']):.1f}" + (f" mu {np.round(fr[n]['mu'], 4).tolist()} falsify {fr[n]['falsify']}" if 'mu' in fr[n] else ""))
for k, v in fr["stats"].items(): print(f"  {k:30s} {v['mean_diff']*(100 if 'succ' in k else 1):+.1f} {v['wins']}/{v['losses']} p={v['p']:.2e}")
print("ABLATION (full reproduces method:", out["ablation_full_matches_method"], ")")
for v in VARS: d = ab[v]; print(f"  {v:11s} cert {f(d['cert']):>11s} >=95%: {d['n95']}/5 mu<0: {d['n_mu_ok']}/5 fits {np.mean(d['fits']):.1f} |Xi| {np.mean(d['xi']):.0f} terms {np.mean(d['nnz']):.1f} val succ {f(d['val_succ'])} robust {f(d['robust'])} ret {np.mean(d['ret']):.1f}")
