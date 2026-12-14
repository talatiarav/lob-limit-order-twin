#!/usr/bin/env bash
# Reproduce every number in the README.  ~45 min on 4 cores.
#   bash run_all.sh                 -> uses data/raw/ if it holds LOBSTER files, else generates data/synth/
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONHASHSEED=0
if ls data/raw/*_message_*.csv >/dev/null 2>&1; then DATA=data/raw; else
  DATA=data/synth; python scripts/make_synthetic_data.py data/synth; fi
python -m pytest -q tests
python scripts/fit_hawkes.py "$DATA" 3          # fit on first 3 days; the rest are held out
python scripts/run_scorecard.py "$DATA" 10      # 10 simulated days vs held-out real days
python scripts/run_ds.py "$DATA"                # step 6
DATA_ROOT="$DATA" python scripts/run_agents.py                  # steps 7-8 
python scripts/hawkes_diagnostics.py "$DATA"    # QQ plots, shared-vs-pair AIC/BIC
DATA_ROOT="$DATA" python scripts/replay_validation.py             # control: replay adapter on twin-generated days
TAG=_1M PPO_STEPS=1000000 N_SEEDS=4 DATA_ROOT="$DATA" python scripts/run_agents.py   # training-budget sensitivity
python scripts/make_readme.py
echo "done -> streamlit run app.py"
