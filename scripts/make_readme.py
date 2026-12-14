"""Assemble README.md from results/ so every table is exactly what the code produced."""
import os, sys, pickle, json
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
import numpy as np, pandas as pd

R = "results"
rd = lambda p: open(f"{R}/{p}").read()

def agent_table(path, venues=("twin", "replay-pessimistic", "replay-queue", "replay-optimistic")):
    r = pd.read_csv(f"{R}/{path}")
    r["agent"] = r.agent.where(~r.agent.str.startswith("PPO"), "PPO")
    rows = []
    for v in venues:
        for a, d in r[r.venue == v].groupby("agent", sort=False):
            rows.append({"venue": v, "agent": a + (f" (mean of {len(d)} seeds)" if a == "PPO" else ""),
                         "score (PnL - inv. penalty)": f"{d.score_mean.mean():+.1f}" + (f"  [seeds {d.score_mean.min():+.0f} .. {d.score_mean.max():+.0f}]" if len(d) > 1 else f" ± {d.score_se.iloc[0]:.1f}"),
                         "PnL": f"{d.pnl_mean.mean():+.1f}", "Sharpe/ep": f"{d.sharpe_ep.mean():+.2f}",
                         "mean |inv| (lots)": f"{d.mean_abs_inv.mean():.1f}", "fills/ep": f"{d.fills.mean():.0f}",
                         "adverse (ticks/fill)": f"{d.adverse.mean():+.2f}"})
    return pd.DataFrame(rows).to_markdown(index=False)

ds = pickle.load(open(f"{R}/ds_experiment.pkl", "rb"))
rows = []
for task, nm in (("A_fill", "A fill prob. (5 s, limit at touch)"), ("B_direction", "B next mid-move sign")):
    for m in ("logit", "hgb"):
        x = ds[task][m]
        rows.append({"task": nm, "model": m, "AUC twin→real": f"{x['twin_on_real']['auc']:.3f}", "AUC real→real": f"{x['real_on_real']['auc']:.3f}",
                     "gap": f"{x['gap_auc']:+.3f}", "gap 95% CI": f"[{x['gap_ci95'][0]:+.3f}, {x['gap_ci95'][1]:+.3f}]",
                     "AUC twin→twin": f"{x['twin_on_twin']['auc']:.3f}", "Brier twin→real": f"{x['twin_on_real']['brier']:.3f}",
                     "Brier real→real": f"{x['real_on_real']['brier']:.3f}", "block-CV AUC (real held-out)": f"{x['blockcv_real_test'][0]:.3f}±{x['blockcv_real_test'][1]:.3f}"})
ds_md = pd.DataFrame(rows).to_markdown(index=False)
br = {t: ds[t]["base_rate"] for t in ds}

val = pd.read_csv(f"{R}/replay_validation.csv")
val["agent"] = val.agent.where(~val.agent.str.startswith("PPO"), "PPO")
vt = (val.groupby(["venue", "agent"], sort=False).agg(score=("score_mean", "mean"), pnl=("pnl_mean", "mean"), fills=("fills", "mean")).round(1).reset_index())
vt_md = vt.to_markdown(index=False)

ap = pickle.load(open(f"{R}/as_params.pkl", "rb"))
sc = pd.read_csv(f"{R}/scorecard.csv")
thr = json.load(open(f"{R}/thresholds.json"))

tmpl = open("scripts/README.template.md").read()
out = tmpl
for k, v in {
    "{{SCORECARD}}": rd("scorecard.md"), "{{ABLATION}}": rd("ablation.md"), "{{HAWKES}}": rd("hawkes_comparison.md"),
    "{{DS}}": ds_md, "{{AGENTS_250K}}": agent_table("agents_summary.csv"),
    "{{AGENTS_1M}}": agent_table("agents_summary_1M.csv", ("twin", "replay-queue")), "{{VALIDATION}}": vt_md,
    "{{N_PASS}}": f"{int(sc.passed.sum())}/{len(sc)}", "{{N_RVR}}": f"{int(sc.rvr_passed.sum())}/{len(sc)}",
    "{{SIG2_TWIN}}": f"{ap['ap']['sigma2']:.2f}", "{{SIG2_REAL}}": f"{ap['real_ref']['sigma2']:.2f}",
    "{{K_TWIN}}": f"{ap['ap']['k']:.2f}", "{{GAMMA}}": f"{ap['gamma']}", "{{THR_DATE}}": thr["_written_utc"][:19],
    "{{FILL_BR_TWIN}}": f"{br['A_fill']['twin']:.2f}", "{{FILL_BR_REAL}}": f"{br['A_fill']['real_test']:.2f}",
}.items():
    out = out.replace(k, v)
open("README.md", "w").write(out)
print("README.md written", len(out), "chars")
