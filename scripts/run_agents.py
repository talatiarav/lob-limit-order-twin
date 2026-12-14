"""Step 7+8: tune AS on the twin, train PPO (several seeds), evaluate in the twin and on real replay."""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from src import data, env, agents, twin, replay

ROOT = os.environ.get("DATA_ROOT", "data/synth")
TAG = os.environ.get("TAG", "")
N_SEEDS = int(os.environ.get("N_SEEDS", 5))
STEPS = int(os.environ.get("PPO_STEPS", 250_000))
N_EVAL = int(os.environ.get("N_EVAL", 100))


def _train(seed):
    import torch; torch.set_num_threads(1)
    P = pickle.load(open("results/twin_params.pkl", "rb"))
    t = time.time()
    m = agents.train_ppo(lambda: env.MMEnv(env.TwinBackend(P)), seed, STEPS)
    m.save(f"results/ppo{TAG}_seed{seed}")
    return seed, time.time() - t


if __name__ == "__main__":
    P = pickle.load(open("results/twin_params.pkl", "rb"))
    days = data.load_all(ROOT)
    F = pickle.load(open("results/hawkes_fit.pkl", "rb")); fit_days, test_days = data.split_days(days, F["n_fit"])
    # ---- AS parameters fitted on the TWIN (never on real data) ----
    twin_day = twin.simulate_day(P, 777, test_days[0].T, test_days[0].t_lo)
    ap = agents.fit_as_market_params(twin_day)
    tw_env = env.MMEnv(env.TwinBackend(P))
    gamma, gdf = agents.tune_gamma(tw_env, ap["sigma2"], ap["k"], seeds=range(10_000, 10_040))
    print("AS params", ap, "gamma*", gamma, flush=True)
    pickle.dump(dict(ap=ap, gamma=gamma, gdf=gdf, real_ref=agents.fit_as_market_params(fit_days[0])), open(f"results/as_params{TAG}.pkl", "wb"))
    # ---- PPO training, one process per seed ----
    if os.environ.get("SKIP_TRAIN") != "1":
        t = time.time()
        with ProcessPoolExecutor(min(4, N_SEEDS)) as ex:
            for s, dt in ex.map(_train, range(N_SEEDS)):
                print(f"  PPO seed {s} trained in {dt:.0f}s", flush=True)
        print(f"training total {time.time()-t:.0f}s", flush=True)
    from stable_baselines3 import PPO
    rl = [agents.PPOAgent(PPO.load(f"results/ppo{TAG}_seed{s}"), f"PPO-seed{s}") for s in range(N_SEEDS)]
    base = [agents.ASAgent(gamma, ap["sigma2"], ap["k"]), agents.TouchAgent()]
    venues = {"twin": (env.MMEnv(env.TwinBackend(P)), range(50_000, 50_000 + N_EVAL))}
    for fm in replay.FILL_MODELS:
        venues[f"replay-{fm}"] = (env.MMEnv(replay.ReplayBackend(test_days, fm)), range(N_EVAL))
    rows, eps = [], {}
    for v, (e, seeds) in venues.items():
        for a in base + rl:
            df = agents.evaluate(a, e, seeds)
            eps[(v, a.name)] = df
            rows.append(agents.summarise(df, a.name, v))
        print("evaluated", v, flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"results/agents_summary{TAG}.csv", index=False)
    pickle.dump(eps, open(f"results/agents_episodes{TAG}.pkl", "wb"))
    print(res.round(2).to_string())
