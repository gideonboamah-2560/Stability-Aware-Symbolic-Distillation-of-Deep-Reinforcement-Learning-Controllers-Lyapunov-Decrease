"""Figures for the IJCAS submission, redrawn from the stored results to Springer's artwork rules:
sans-serif lettering (Liberation Sans = Arial metrics), 174 mm (full) / 84 mm (single column) widths,
EPS (vector, fonts embedded) for submission plus PDF for LaTeX and 600-dpi PNG for the Word version.
Categorical colours: validated reference palette (5 slots, light mode); every series also has its own marker."""
import json, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "mathtext.bf": "Liberation Sans:bold", "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
    "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#191919", "text.color": "#191919",
    "ps.fonttype": 42, "pdf.fonttype": 42, "savefig.dpi": 600})
TEXT2, GRID = "#666666", "#e6e6e6"
OUT = "figs_ijcas"; os.makedirs(OUT, exist_ok=True)

# fixed entity -> colour/marker assignment (never re-ordered between figures)
STYLE = {
    "Symbolic-certified": ("#257de0", "o", "Symbolic-certified (method)"),
    "Symbolic-stable":    ("#f47230", "s", "Symbolic-stable"),
    "Symbolic-plain":     ("#00b894", "^", "Symbolic-plain"),
    "Teacher (SAC)":      ("#f2a600", "D", "Teacher (SAC)"),
    "Tree (128 leaves)":  ("#ee7fac", "v", "Tree (128 leaves)"),
}
ORDER = ["Symbolic-certified", "Symbolic-stable", "Symbolic-plain", "Teacher (SAC)", "Tree (128 leaves)"]


def save(fig, name):
    for ext in ("eps", "pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def style_ax(a):
    a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True)


# ---------------- Fig. 1: lambda_stab sweep (validation, seeds 0-4) ----------------
sel = json.load(open("results/select.json")); LAMS = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0]; S = range(5)
vr = np.array([[sel[f"{s}/sym/{l}"]["viol"] for l in LAMS] for s in S])
rr = np.array([[sel[f"{s}/sym/{l}"]["ret"] for l in LAMS] for s in S])
tv = np.array([sel[f"{s}/teacher"]["viol"] for s in S])
fig, ax = plt.subplots(1, 2, figsize=(84 * MM, 40 * MM)); x = np.arange(len(LAMS)); c = STYLE["Symbolic-stable"][0]
ax[0].errorbar(x, 100 * vr.mean(0), 100 * vr.std(0), color=c, marker="s", ms=3.5, lw=1.2, capsize=1.8, elinewidth=0.7)
ax[0].axhline(100 * tv.mean(), ls="--", c=TEXT2, lw=0.8); ax[0].text(len(LAMS) - 1, 100 * tv.mean() + 1.5, "teacher", ha="right", fontsize=6.5, color=TEXT2)
ax[0].set_ylabel("Grid violations in $D$ (%)")
ax[1].errorbar(x, rr.mean(0), rr.std(0), color=c, marker="s", ms=3.5, lw=1.2, capsize=1.8, elinewidth=0.7)
ax[1].set_ylabel("Validation return")
for a in ax:
    a.set_xticks(x); a.set_xticklabels([f"{l:g}" for l in LAMS]); a.set_xlabel(r"$\lambda_{\rm stab}$"); style_ax(a)
fig.tight_layout(w_pad=1.2); save(fig, "Fig1")

# ---------------- Fig. 2: robustness (test, seeds 0-4) ----------------
R = json.load(open("results/test2.json")); CONDS = R["conds"]
g = lambda s, n: R["data"][f"{s}/{n}"]
groups = [("mass x", "Mass scale", [1.0]), ("length x", "Length scale", [1.0]), ("noise ", "Noise std (rad, rad/s)", [0.0]),
          ("umax ", "Torque limit", [2.0]), ("push ", "Push (rad/s)", [0.0])]
fig, axs = plt.subplots(1, 5, figsize=(174 * MM, 52 * MM), sharey=True)
for a, (pre, lab, nx) in zip(axs, groups):
    cs = [k for k in CONDS if k.startswith(pre)]; xs = nx + [float(k[len(pre):]) for k in cs]; cs = ["nominal"] + cs
    o = np.argsort(xs); xs = np.array(xs)[o]; cs = np.array(cs)[o]
    for n in ORDER:
        col, mk, lbl = STYLE[n]
        m = np.array([[np.mean(g(s, n)["cond"][k]["succ"]) for k in cs] for s in S])
        eb = a.errorbar(xs, 100 * m.mean(0), 100 * m.std(0), color=col, marker=mk, ms=3.2, lw=1.1, capsize=1.4, elinewidth=0.6,
                        markeredgecolor="white", markeredgewidth=0.4, label=lbl)
        light = tuple(0.45 * np.array(matplotlib.colors.to_rgb(col)) + 0.55)   # tint instead of alpha (EPS has no transparency)
        for art in eb[1] + eb[2]: art.set_color(light)
    a.set_xlabel(lab); a.set_ylim(-5, 108); style_ax(a)
axs[0].set_ylabel("Test success (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04), handlelength=1.8, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.6); save(fig, "Fig3")  # robustness = Fig. 3 in text order

# ---------------- Fig. 3: where the decrease condition fails, and the certified level (seed 0) ----------------
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from common import V_np
import distill as Dm
CB = json.load(open("results/cert_baselines.json"))
sel_w = {"Symbolic-plain": sel["0/sym/0.0"]["w"], "Symbolic-stable": sel["0/sym/10.0"]["w"],
         "Symbolic-certified": json.load(open("results/cegis_s0_lam100.json"))[-1]["w"]}
cfrac = {"Symbolic-plain": CB["0/Symbolic-plain"]["frac"], "Symbolic-stable": CB["0/Symbolic-stable"]["frac"],
         "Symbolic-certified": R["data"]["0/Symbolic-certified"]["cert_frac"]}
th, w = np.meshgrid(np.linspace(-0.16, 0.16, 481), np.linspace(-1.2, 1.2, 481)); V = V_np(th, w)
inD = (V <= Dm.C) & (V > 1e-9); CRIT, OKC = "#d03b3b", "#e3e3e3"
fig, axs = plt.subplots(1, 3, figsize=(174 * MM, 55 * MM), sharey=True)
for a, n in zip(axs, ["Symbolic-plain", "Symbolic-stable", "Symbolic-certified"]):
    pol = Dm.Symbolic(np.array(sel_w[n])); obs = np.stack([np.cos(th.ravel()), np.sin(th.ravel()), w.ravel()], 1)
    bad = Dm.lyap_violation(th.ravel(), w.ravel(), pol(obs)).reshape(th.shape)
    img = np.full(th.shape, np.nan); img[inD] = 0; img[inD & bad] = 1
    a.imshow(img, origin="lower", extent=[-0.16, 0.16, -1.2, 1.2], aspect="auto", cmap=ListedColormap([OKC, CRIT]),
             vmin=0, vmax=1, interpolation="nearest")
    a.contour(th, w, V, levels=[Dm.C], colors=[TEXT2], linewidths=0.8, linestyles="--")
    if cfrac[n] > 0: a.contour(th, w, V, levels=[cfrac[n] * Dm.C], colors=[STYLE["Symbolic-certified"][0]], linewidths=1.4)
    a.set_title(f"{n}\ngrid violations {100 * R['data'][f'0/{n}']['viol']:.2f}% of $D$, certified {100 * cfrac[n]:.1f}%", fontsize=6.8)
    a.set_xlabel(r"$\theta$ (rad)")
axs[0].set_ylabel(r"$\dot{\theta}$ (rad/s)")
leg = [Line2D([], [], marker="s", ls="", color=CRIT, ms=5, label="decrease condition (3) violated"),
       Line2D([], [], marker="s", ls="", color=OKC, ms=5, label="condition holds"),
       Line2D([], [], color=TEXT2, ls="--", lw=0.8, label="boundary of $D$"),
       Line2D([], [], color=STYLE["Symbolic-certified"][0], lw=1.4, label="certified level $V=c^\\star$")]
fig.legend(handles=leg, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.6); save(fig, "Fig2")  # violation maps = Fig. 2 in text order
print("figures written to", OUT, sorted(os.listdir(OUT)))
