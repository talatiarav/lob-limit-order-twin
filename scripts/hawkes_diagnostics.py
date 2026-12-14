import sys, os, pickle
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from src import data, hawkes as H
from src.data import CODE_NAMES
root = sys.argv[1] if len(sys.argv) > 1 else "data/synth"
F = pickle.load(open("results/hawkes_fit.pkl", "rb")); seas = F["seas"]
fit_days, test_days = data.split_days(data.load_all(root), F["n_fit"])
def arr(d): return seas.to_op(d.ev["t"].values) - seas.to_op(d.t_lo), d.ev["code"].values.astype(np.int64)
rows = []
for nm in ("shared", "pair"):
    f = F[nm]
    ks_in = np.nanmean(H.ks_exp(H.time_rescaling(f, *arr(fit_days[0]), seas.T_op)))
    ks_out = np.nanmean(H.ks_exp(H.time_rescaling(f, *arr(test_days[0]), seas.T_op)))
    ht = [arr(d)[0] for d in test_days]; hy = [arr(d)[1] for d in test_days]
    rows.append(dict(model=nm, n_params=f.n_params, nll=round(f.nll, 1), AIC=round(f.aic, 1), BIC=round(f.bic, 1),
                     rho=round(f.rho, 3), held_out_nll_per_event=round(H.eval_nll(f, ht, hy, [seas.T_op] * len(ht)) / sum(map(len, ht)), 4),
                     mean_KS_rescaled_in=round(ks_in, 3), mean_KS_rescaled_out=round(ks_out, 3)))
df = pd.DataFrame(rows); df.to_csv("results/hawkes_comparison.csv", index=False); print(df.to_string(index=False))
open("results/hawkes_comparison.md", "w").write(df.to_markdown(index=False))
f = F["pair"]
print("\nalpha (branching matrix, row=target, col=source), order", CODE_NAMES); print(np.round(f.alpha, 3))
print("beta shared =", round(F["shared"].beta, 2), " per-pair beta range", f.Bmat.min().round(2), f.Bmat.max().round(2))
fig, axs = plt.subplots(2, 6, figsize=(17, 5.8))
for r, (lab, d) in enumerate((("in-sample (fit day)", fit_days[0]), ("held-out day", test_days[0]))):
    inc = H.time_rescaling(f, *arr(d), seas.T_op)
    H.qq_plot(inc, CODE_NAMES, ax_list=axs[r])
    axs[r, 0].set_ylabel(lab + "\nrescaled")
fig.suptitle("Time-rescaling QQ plots (per-pair beta). Exp(1) = well specified"); fig.tight_layout(); fig.savefig("figures/hawkes_qq.png", dpi=120)
