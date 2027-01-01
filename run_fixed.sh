set -e
python3 certify_baselines.py
bash run_sweep.sh
python3 eval_cert.py
python3 analysis2.py > results/analysis2_log.txt
python3 ball_bound.py
echo CHAIN_DONE
