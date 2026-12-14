"""Fit shared-beta and per-pair-beta Hawkes on the FIT days; report LL/AIC, rho, time-rescaling."""
import sys, os, time, pickle, json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np
from src import data, hawkes as H

root = sys.argv[1] if len(sys.argv) > 1 else "data/synth"
n_fit = int(sys.argv[2]) if len(sys.argv) > 2 else 3
days = data.load_all(root)
fit_days, test_days = data.split_days(days, n_fit)
seas = H.Seasonality(fit_days[0].t_lo, fit_days[0].t_hi).fit(fit_days)

def op_arrays(ds):
    ts, ty, T = [], [], []
    for d in ds:
        ts.append(seas.to_op(d.ev["t"].values) - seas.to_op(d.t_lo))
        ty.append(d.ev["code"].values.astype(np.int64)); T.append(seas.T_op)
    return ts, ty, T

ft, fy, fT = op_arrays(fit_days)
t0 = time.time(); shared = H.fit_hawkes(ft, fy, fT, "shared", verbose=True)
print(f"shared  nll={shared.nll:.1f} beta={shared.beta:.3f} rho={shared.rho:.3f} k={shared.n_params} AIC={shared.aic:.1f} ({time.time()-t0:.0f}s, nit={shared.nit})", flush=True)
t0 = time.time(); pair = H.fit_hawkes(ft, fy, fT, "pair", init=shared.x, verbose=True, maxiter=int(os.environ.get("PAIR_ITERS", 250)))
print(f"pair    nll={pair.nll:.1f} rho={pair.rho:.3f} k={pair.n_params} AIC={pair.aic:.1f} ({time.time()-t0:.0f}s, nit={pair.nit})", flush=True)
# hold-out likelihood per event
ht, hy, hT = op_arrays(test_days)
for nm, f in (("shared", shared), ("pair", pair)):
    print(nm, "held-out nll/event:", H.eval_nll(f, ht, hy, hT) / sum(len(x) for x in ht))
os.makedirs("results", exist_ok=True)
pickle.dump(dict(shared=shared, pair=pair, seas=seas, n_fit=n_fit), open("results/hawkes_fit.pkl", "wb"))
