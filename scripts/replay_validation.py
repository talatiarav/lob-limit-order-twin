"""Control experiment: does the replay approximation itself bias results?
Run the same agents (a) in the twin's own matching engine and (b) through the REPLAY adapter fed
with twin-generated days.  The market model is identical, so any difference is replay mechanics
(no self-impact, approximate queue position), NOT the sim-to-real model gap."""
import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from src import data, env, agents, twin, replay
from stable_baselines3 import PPO
P = pickle.load(open("results/twin_params.pkl", "rb"))
A = pickle.load(open("results/as_params.pkl", "rb"))
days = data.load_all(os.environ.get("DATA_ROOT", "data/synth")); F = pickle.load(open("results/hawkes_fit.pkl", "rb"))
fit_days, test_days = data.split_days(days, F["n_fit"])
tw_days = twin.simulate_days(P, 4, test_days[0].T, test_days[0].t_lo, seed0=9000)
ags = [agents.ASAgent(A["gamma"], A["ap"]["sigma2"], A["ap"]["k"]), agents.TouchAgent()] + \
      [agents.PPOAgent(PPO.load(f"results/ppo_seed{s}"), f"PPO-seed{s}") for s in range(5)]
venues = {"twin engine (own orders in book)": env.MMEnv(env.TwinBackend(P))}
for fm in replay.FILL_MODELS:
    venues[f"replay adapter on TWIN days [{fm}]"] = env.MMEnv(replay.ReplayBackend(tw_days, fm))
rows = []
for v, e in venues.items():
    for a in ags:
        rows.append(agents.summarise(agents.evaluate(a, e, range(70_000, 70_100)), a.name, v))
df = pd.DataFrame(rows); df.to_csv("results/replay_validation.csv", index=False)
pd.set_option("display.width", 220)
print(df[["agent", "venue", "score_mean", "score_se", "pnl_mean", "mean_abs_inv", "fills", "adverse"]].round(2).to_string(index=False))
