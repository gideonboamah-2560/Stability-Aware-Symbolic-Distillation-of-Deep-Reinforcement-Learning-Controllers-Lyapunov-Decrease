"""LaTeX tables for the second revision (ablation, stronger baselines, fresh seeds) from results/report3.json."""
import json, numpy as np
r = json.load(open("results/report3.json"))
P = lambda v, k=1: f"{100*np.mean(v):.{k}f}$\\pm${100*np.std(v):.{k}f}"
Rn = lambda v: f"${np.mean(v):.1f}\\pm{np.std(v):.1f}$"


def ptex(p):
    if p < 1e-3: m, e = f"{p:.1e}".split("e"); return f"${m}\\times10^{{{int(e)}}}$"
    return f"${p:.3f}$"


# ---- T5: ablation ----
names = {"abs": "Absolute penalty (Symbolic-stable)", "abs+cex10": "Absolute penalty + counterexamples", "abs+cex100": "Absolute penalty ($\\lambda_{\\mathrm{stab}}=100$) + counterexamples",
         "ratio": "Ratio penalty, no counterexamples", "ratio+rand": "Ratio penalty + matched random samples", "full": "Ratio penalty + counterexamples (method)"}
ab = r["ablation"]
T5 = ["\\begin{table}[H]\\centering\\caption{Ablation over teacher seeds 0--4 (same DAgger data and stopping rule for every variant; mean$\\pm$std). "
      "$\\ge$95\\%: seeds whose certified share reaches the target; $\\mu<0$: seeds passing the linearised test; Fits: verifier calls; Robust: test success over 22 conditions.}\\label{tab:abl}",
      "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lcccccc}\\hline Variant & Certified (\\%) & $\\ge$95\\% & $\\mu<0$ & Fits & Val. success (\\%) & Robust (\\%)\\\\\\hline"]
for v in ["abs", "abs+cex10", "abs+cex100", "ratio", "ratio+rand", "full"]:
    d = ab[v]; T5.append(f"{names[v]} & {P(d['cert'])} & {d['n95']}/5 & {d['n_mu_ok']}/5 & {np.mean(d['fits']):.1f} & {P(d['val_succ'])} & {P(d['robust'])}\\\\")
T5 += ["\\hline\\end{tabular}}\\end{table}"]

# ---- T6: stronger baselines ----
b = r["baselines"]; rep2 = json.load(open("results/report2.json")); t2 = rep2["table"]["Symbolic-certified"]
T6 = ["\\begin{table}[H]\\centering\\caption{Stronger baselines on the test protocol (mean$\\pm$std over teacher seeds 0--4; the energy controller is teacher-free). "
      "Certified: share of $\\mathcal{D}$ proved by the verifier; for trees, which are piecewise constant, the entry is an upper bound: the lowest level, relative to $c$, at which a genuine counterexample was found.}\\label{tab:base}",
      "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccc}\\hline Controller & Size & Certified (\\%) & Return & Success (\\%) & Robust (\\%)\\\\\\hline"]
e = b["Energy swing-up + LQR"]
T6.append(f"Energy swing-up + LQR~\\cite{{astrom2000swinging}} & switched law & {100*e['cert'][0]:.1f} & ${e['ret'][0]:.1f}$ & {100*e['succ'][0]:.1f} & {100*e['robust'][0]:.1f}\\\\")
v = b["VIPER (Q-weighted tree)"]
mant, ex = f"{100*max(v['cert_upper']):.0e}".split("e")
T6.append(f"VIPER, Q-weighted~\\cite{{bastani2018viper}} & {int(min(v['leaves']))}--{int(max(v['leaves']))} leaves & $\\le{mant}\\times10^{{{int(ex)}}}$ & {Rn(v['ret'])} & {P(v['succ'])} & {P(v['robust'])}\\\\")
g = b["Symbolic regression (gplearn)"]
T6.append(f"Symbolic regression~\\cite{{gplearn}} & {int(min(g['length']))}--{int(max(g['length']))} nodes & {100*np.mean(g['cert']):.1f} & {Rn(g['ret'])} & {P(g['succ'])} & {P(g['robust'])}\\\\")
T6.append(f"Symbolic-certified (this paper) & {t2['nnz'][0]:.1f} terms & {100*t2['cert'][0]:.1f}$\\pm${100*t2['cert'][1]:.1f} & ${t2['ret'][0]:.1f}\\pm{t2['ret'][1]:.1f}$ & {100*t2['succ'][0]:.1f}$\\pm${100*t2['succ'][1]:.1f} & {100*t2['allsucc'][0]:.1f}$\\pm${100*t2['allsucc'][1]:.1f}\\\\")
T6 += ["\\hline\\end{tabular}}\\end{table}"]

# ---- T7: fresh seeds ----
f = r["fresh"]
T7 = ["\\begin{table}[H]\\centering\\caption{Out-of-sample confirmation on five fresh teachers (seeds 5--9), trained after every design choice was fixed; $\\lambda_r="
      + f"{f['lam_r']:g}" + "$ applied unchanged (mean$\\pm$std). Every reported certificate passed the end-to-end falsification check.}\\label{tab:fresh}",
      "\\resizebox{\\textwidth}{!}{\\begin{tabular}{lccccc}\\hline Controller & Certified (\\%) & $\\mu<0$ & Return & Success (\\%) & Robust (\\%)\\\\\\hline"]
for n in ["Teacher (SAC)", "Symbolic-plain", "Symbolic-stable", "Symbolic-certified"]:
    d = f[n]; c = "n/a" if "cert" not in d else (P(d["cert"]) if n != "Symbolic-plain" or np.max(d["cert"]) > 0 else "0.0")
    mu = "n/a" if "mu" not in d else f"{int(sum(np.array(d['mu']) < 0))}/5"
    T7.append(f"{n} & {c} & {mu} & {Rn(d['ret'])} & {P(d['succ'])} & {P(d['robust'])}\\\\")
T7 += ["\\hline\\end{tabular}}\\end{table}"]

json.dump(dict(T5="\n".join(T5), T6="\n".join(T6), T7="\n".join(T7)), open("tables3.json", "w"))
print("\n\n".join(["\n".join(T5), "\n".join(T6), "\n".join(T7)]))
