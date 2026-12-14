"""Scorecard for the main twin + ablations (all judged on HELD-OUT real days)."""
import sys, os, pickle, time
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd
from src import data, stats as ST, twin, fidelity as FD

root = sys.argv[1] if len(sys.argv) > 1 else "data/synth"
n_sim = int(sys.argv[2]) if len(sys.argv) > 2 else 10
days = data.load_all(root)
F = pickle.load(open("results/hawkes_fit.pkl", "rb"))
fit_days, test_days = data.split_days(days, F["n_fit"])
T, t_lo = test_days[0].T, test_days[0].t_lo
real, ref = ST.compute_stats(test_days), ST.compute_stats(fit_days)

variants = {
    "MAIN: per-pair beta + state(total)": twin.calibrate_twin(fit_days, F["pair"], F["seas"], 2),
    "shared beta + state(total)":          twin.calibrate_twin(fit_days, F["shared"], F["seas"], 2),
    "per-pair beta + state(baseline, spec)": twin.calibrate_twin(fit_days, F["pair"], F["seas"], 1),
    "per-pair beta, no state dependence":  twin.calibrate_twin(fit_days, F["pair"], F["seas"], 0),
}
os.makedirs("results", exist_ok=True)
abl, main_df = [], None
for name, P in variants.items():
    t = time.time(); sim_days = twin.simulate_days(P, n_sim, T, t_lo)
    sim = ST.compute_stats(sim_days)
    df = FD.scorecard(real, sim, ref)
    abl.append(dict(variant=name, passed=int(df.passed.sum()), total=len(df),
                    **{f"{g}_pass": f"{int(df[df.group == g].passed.sum())}/{int((df.group == g).sum())}" for g in df.group.unique()}))
    print(f"{name}: {int(df.passed.sum())}/{len(df)}  ({time.time()-t:.0f}s)", flush=True)
    if main_df is None:
        main_df = df
        pickle.dump(P, open("results/twin_params.pkl", "wb"))
        pickle.dump(dict(real=real, sim=sim, ref=ref), open("results/stats.pkl", "wb"))
        FD.overlay_figures(real, sim, sim_days, test_days, "figures")
        # per-day curves for the app's envelope
        pickle.dump(dict(acf=[ST.signed_flow_acf(d) for d in sim_days], sig=[ST.signature(d) for d in sim_days]),
                    open("results/sim_day_curves.pkl", "wb"))
main_df.to_csv("results/scorecard.csv", index=False)
open("results/scorecard.md", "w").write(FD.to_markdown(main_df))
ab = pd.DataFrame(abl); ab.to_csv("results/ablation.csv", index=False)
open("results/ablation.md", "w").write(ab.to_markdown(index=False))
rv = f"real-vs-real reference (fit days vs held-out days): {int(main_df.rvr_passed.sum())}/{len(main_df)}"
print(FD.to_markdown(main_df)); print("\n", ab.to_string(index=False)); print(rv)
