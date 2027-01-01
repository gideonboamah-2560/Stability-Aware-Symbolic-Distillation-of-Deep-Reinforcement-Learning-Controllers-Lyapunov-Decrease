# Certificate-Guided Symbolic Distillation of Deep RL Controllers (Pendulum-v1)

Code, trained models and results for the paper *Certificate-Guided Symbolic Distillation of Deep
Reinforcement Learning Controllers with Formally Verified Lyapunov Decrease* (G. F. Tano-Boamah).

A soft actor-critic (SAC) teacher is distilled with DAgger into a sparse symbolic controller (ten odd
monomials of cos θ, sin θ, θ̇). A sound interval-arithmetic verifier proves the Lyapunov decrease
condition V(x⁺) ≤ (1−α)V(x) on a region D near upright, and its counterexamples are fed back into
training (certificate-guided distillation).

**Headline results (10 teacher seeds):** certificate-guided students are formally certified on
96.9 ± 0.4% of D (five development teachers) and 96.9 ± 1.0% (five fresh teachers), versus 0% for plain
distillation and 14.8 ± 19.9% for an absolute Lyapunov penalty (saturated LQR reference 99.6%); robust
success over 22 test conditions is 84.1% versus 68.0% for plain distillation (Wilcoxon p = 4.4 × 10⁻⁷),
at a cost in return (−188.2 versus −157.0). A hand-designed energy swing-up + LQR controller outperforms
all distilled controllers on this system (99.6% certified, 89.2% robust success).

## Requirements
`pip install -r requirements.txt` (pinned to the versions used for teachers 5–9). Each model zip records the
versions it was trained with in `system_info.txt`: teachers 0–4 used Python 3.12.3, stable-baselines3 2.9.0,
torch 2.14.1 and numpy 2.4.4; teachers 5–9 used Python 3.13.18 and the versions in `requirements.txt`; gymnasium
1.4.0 throughout. All runs use one CPU core.

## Reproduction
`bash run_all.sh` runs every step below in order. Every stage saves its output in `results/`, so any step can
also be re-run on its own using the files provided.

### Part 1: original pipeline (teachers, baselines, test protocol), about 1.5 h
| Step | Command | Output |
|---|---|---|
| 1 | `python3 region.py` | LQR Lyapunov candidate P, region D, α (`results/region.json`) |
| 2 | `python3 test_sim.py` | checks the simulator matches Gymnasium (max return error ≈ 5×10⁻⁵) |
| 3 | `for s in 0 1 2 3 4; do python3 train_teacher.py $s; done` | five SAC teachers (`models/`) |
| 4 | `python3 experiment.py` | DAgger students and hyper-parameter sweeps on VALIDATION states |
| 5 | `python3 test_stage.py` | selection rules; 22 conditions and region of attraction on TEST states |
| 6 | `python3 analysis.py && python3 tables.py` | original figures and tables |

### Part 2: revision (formal certification and certificate-guided distillation), about 15 min
| Step | Command | Output |
|---|---|---|
| 7 | `python3 certify_baselines.py` | certifies LQR, plain and stability-aware students (Table 2) |
| 8 | `bash run_sweep.sh` | certificate-guided distillation, λ_r ∈ {1, 3, 10, 30, 100} × 5 seeds (caches DAgger data in `results/dagger_s*.npz`) |
| 9 | `python3 eval_cert.py` | applies the λ_r rule on validation data, evaluates the selected students on the TEST protocol (`results/test2.json`) |
| 10 | `python3 analysis2.py` | tables, statistics, gains, linearised tests, figures (`results/report2.json`, `figs2/`) |
| 11 | `python3 ball_bound.py` | verification timing and the excluded-ball invariance bound |
| 12 | `python3 build_tables.py` | LaTeX tables for the manuscript |

### Part 3: second revision (verifier fix, ablation, stronger baselines, fresh teachers)
| Step | Command | Output |
|---|---|---|
| 13 | `bash run_fixed.sh` | re-runs steps 7–11 with the corrected verifier (see note below) |
| 14 | `for v in abs abs+cex10 abs+cex100 ratio ratio+rand full; do for s in 0 1 2 3 4; do python3 ablation.py $v $s; done; done` | ablation (`results/abl_*.json`) |
| 15 | `python3 baselines.py energy`; `python3 baselines.py viper <s>`; `python3 baselines.py gp_pilot`; `python3 baselines.py gp <s>`; `python3 baselines.py gpd_pilot`; `python3 baselines.py gpd <s>` | energy swing-up + LQR, VIPER (Q-weighted), symbolic regression in the DAgger loop |
| 16 | `for s in 5 6 7 8 9; do python3 train_teacher.py $s; python3 fresh.py $s; done` | out-of-sample confirmation on fresh teachers |
| 17 | `python3 analysis3.py && python3 build_tables3.py` | summaries (`results/report3.json`) and LaTeX tables |
| 18 | `python3 figs_ijcas.py` | the paper's Figs. 1–3 (`figs_ijcas/`) |

**Verifier fix (second revision).** An earlier version of `certify2.py` discarded a box as soon as its centre
violated the decrease condition, although parts of the box with smaller V were still unproven; certified levels
were therefore slightly too high. The corrected search keeps splitting such boxes, reports only the first
violating centre per branch as a training counterexample, and every certificate is now checked end-to-end by
`certify2.falsify` (10 million sample points, zero violations required). Results produced with the faulty
version are kept in `results/buggy_verifier/` for transparency only.

## Repository layout
- `*.py`, `*.sh`: all code (see Main files below).
- `models/`: the ten SAC teachers (seeds 0–4 for development, 5–9 fresh).
- `results/`: every log, selection record, test result and certificate behind the paper's numbers;
  `results/buggy_verifier/` holds the results of the faulty verifier version, for transparency only.
- `figs_ijcas/`: the paper's figures (Fig. 1 λ_stab sweep, Fig. 2 violation maps, Fig. 3 robustness);
  `figs/` and `figs2/`: figures from the earlier pipeline stages (`analysis.py`, `analysis2.py`).

## Main files
| File | Purpose |
|---|---|
| `common.py`, `sim.py` | exact Pendulum-v1 dynamics, LQR, feature library, vectorised simulator |
| `distill.py` | DAgger, sparse symbolic fitting, absolute Lyapunov penalty, tree baseline |
| `certify2.py` | **sound verifier**: natural and mean-value interval forms, outward rounding, branch-and-bound |
| `certify.py` | first-version verifier (natural form only); also provides the linearised test `lmi_ok` |
| `cegis.py` | **certificate-guided distillation**: ratio penalty plus counterexample feedback |
| `protocol.py` | shared test protocol (22 conditions, region of attraction) |
| `ablation.py`, `baselines.py`, `fresh.py` | second-revision experiments |
| `analysis3.py`, `build_tables3.py`, `figs_ijcas.py` | summaries, LaTeX tables and the paper's figures |
| `results/` | all selection logs, test results and certification outputs |

## Notes
- Settings are chosen only on validation starts (seed 777); results come only from test starts (seed 2026).
- Certificates refer to the nominal model and exclude a ball with V < 10⁻⁴c, handled by the linearised test.
- SAC training is not bit-for-bit deterministic across machines; re-trained teachers may differ slightly.

## License
Released under the MIT License (see `LICENSE`).
