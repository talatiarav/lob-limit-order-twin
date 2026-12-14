import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from src import data, twin, fill_model as FM
days = data.load_all(sys.argv[1] if len(sys.argv) > 1 else "data/synth")
F = pickle.load(open("results/hawkes_fit.pkl", "rb")); fit_days, test = data.split_days(days, F["n_fit"])
P = pickle.load(open("results/twin_params.pkl", "rb"))
sim = twin.simulate_days(P, 10, test[0].T, test[0].t_lo, seed0=3000)
res = FM.run_experiment(sim, fit_days, test)
pickle.dump(res, open("results/ds_experiment.pkl", "wb"))
for task in res:
    print(task, res[task]["n"], "base rates", {k: round(v, 3) for k, v in res[task]["base_rate"].items()})
    for m in ("logit", "hgb"):
        r = res[task][m]
        print(f"  {m:6s} AUC twin->real {r['twin_on_real']['auc']:.3f} | real->real {r['real_on_real']['auc']:.3f} | "
              f"gap {r['gap_auc']:+.3f} CI[{r['gap_ci95'][0]:+.3f},{r['gap_ci95'][1]:+.3f}] | twin->twin {r['twin_on_twin']['auc']:.3f} | "
              f"Brier twin->real {r['twin_on_real']['brier']:.3f} vs real->real {r['real_on_real']['brier']:.3f}")
