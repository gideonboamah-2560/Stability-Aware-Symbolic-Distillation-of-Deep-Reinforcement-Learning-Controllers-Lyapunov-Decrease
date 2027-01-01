#!/usr/bin/env bash
# Full pipeline, in order. Saved results in results/ let any stage be re-run on its own.
# One CPU core; roughly 1.5 h (part 1) + 15 min (part 2) + several hours (part 3).
set -e

# Part 1: region, simulator check, teachers 0-4, DAgger students, test protocol
python3 region.py
python3 test_sim.py
for s in 0 1 2 3 4; do [ -f models/sac_seed$s.zip ] || python3 train_teacher.py $s; done
python3 experiment.py
python3 test_stage.py
python3 analysis.py && python3 tables.py

# Part 2 (with the corrected verifier): certification, certificate-guided sweep, test evaluation
bash run_fixed.sh
python3 build_tables.py

# Part 3: ablation, stronger baselines, fresh teachers 5-9
for v in abs abs+cex10 abs+cex100 ratio ratio+rand full; do
  for s in 0 1 2 3 4; do python3 ablation.py $v $s; done
done
python3 baselines.py energy
for s in 0 1 2 3 4; do python3 baselines.py viper $s; done
python3 baselines.py gp_pilot
for s in 0 1 2 3 4; do python3 baselines.py gp $s; done
python3 baselines.py gpd_pilot
for s in 0 1 2 3 4; do python3 baselines.py gpd $s; done
for s in 5 6 7 8 9; do
  [ -f models/sac_seed$s.zip ] || python3 train_teacher.py $s
  python3 fresh.py $s
done
python3 analysis3.py && python3 build_tables3.py
python3 figs_ijcas.py
echo ALLDONE
