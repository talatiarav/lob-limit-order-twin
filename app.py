"""Streamlit front-end:  streamlit run app.py"""
import os, pickle, json
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import stats as ST
from src.data import CODE_NAMES

st.set_page_config(page_title="LOB Twin", layout="wide")
R = "results"


@st.cache_data
def load(name):
    p = os.path.join(R, name)
    if not os.path.exists(p):
        return None
    return pickle.load(open(p, "rb")) if p.endswith(".pkl") else pd.read_csv(p)


stats = load("stats.pkl")
if stats is None:
    st.error("Run `bash run_all.sh` first (results/ is empty)."); st.stop()
real, sim = stats["real"], stats["sim"]
src_note = "a simulated reference market in LOBSTER format (not real exchange data)" \
    if os.path.exists("data/synth") and not os.listdir("data/raw") else "real LOBSTER data"
st.warning(f"**RESEARCH PROTOTYPE** - numbers shown come from {src_note}. They demonstrate the methodology, "
           "not the behaviour of any real security. Drop real LOBSTER files in `data/raw/` and re-run to replace them.", icon="⚠️")
st.title("Limit-order-book digital twin")
st.caption("Hawkes-driven LOB simulator, judged on a fidelity scorecard against HELD-OUT days, then used to train ML models and a market maker.")

tab1, tab2, tab3, tab4 = st.tabs(["Fidelity scorecard", "Pick a statistic", "ML: twin → real", "Market-making agents"])

with tab1:
    sc = load("scorecard.csv")
    thr = json.load(open(f"{R}/thresholds.json"))
    c1, c2, c3 = st.columns(3)
    c1.metric("Checks passed (twin)", f"{int(sc.passed.sum())}/{len(sc)}")
    if "rvr_passed" in sc:
        c2.metric("Real-vs-real reference", f"{int(sc.rvr_passed.sum())}/{len(sc)}",
                  help="fit days vs held-out days: the best any model can expect given day-to-day variation")
    c3.metric("Thresholds fixed", thr["_written_utc"][:10], help=thr["_note"])
    show = sc.copy()
    show["passed"] = show.passed.map({True: "PASS", False: "FAIL"})
    if "rvr_passed" in show: show["rvr_passed"] = show.rvr_passed.map({True: "PASS", False: "fail"})
    st.dataframe(show.style.map(lambda v: "background-color:#fadbd8" if v == "FAIL" else ("background-color:#d5f5e3" if v == "PASS" else ""),
                                subset=["passed"]), width="stretch", height=620)
    ab = load("ablation.csv")
    if ab is not None:
        st.subheader("Ablation (same held-out days, same thresholds)")
        st.dataframe(ab, width="stretch")
    for f in ("spread_book.png", "acf_signature_returns.png", "impact_imbalance.png", "interarrival.png"):
        if os.path.exists(f"figures/{f}"):
            st.image(f"figures/{f}")

with tab2:
    stat = st.selectbox("Statistic", ["Spread distribution", "Book shape", "Inter-arrival times", "Signed-flow ACF",
                                      "Signature plot", "Mid returns", "Price impact", "Imbalance vs next move"])
    fig, ax = plt.subplots(figsize=(7, 4))
    C = ("#1f77b4", "#ff7f0e")
    if stat == "Spread distribution":
        k = np.arange(1, 11); ax.bar(k - .2, real["spread_pmf"], .4, label="real", color=C[0]); ax.bar(k + .2, sim["spread_pmf"], .4, label="twin", color=C[1]); ax.set_yscale("log"); ax.set_xlabel("ticks")
    elif stat == "Book shape":
        for S, c, l in ((real, C[0], "real"), (sim, C[1], "twin")):
            ax.plot(range(1, 6), S["book_bid"], "o-", c=c, label=f"{l} bid"); ax.plot(range(1, 6), S["book_ask"], "s--", c=c, label=f"{l} ask")
        ax.set_xlabel("level")
    elif stat == "Inter-arrival times":
        t = st.selectbox("Event type", range(6), format_func=lambda i: CODE_NAMES[i])
        for S, c, l in ((real, C[0], "real"), (sim, C[1], "twin")):
            x = np.sort(S["interarrival"][t]); y = 1 - np.arange(1, len(x) + 1) / len(x); s = np.linspace(0, len(x) - 2, 400).astype(int)
            ax.loglog(np.maximum(x[s], 1e-6), y[s], c=c, label=l)
        ax.set_xlabel("seconds"); ax.set_ylabel("CCDF")
    elif stat == "Signed-flow ACF":
        lags = np.arange(1, ST.ACF_MAXLAG + 1)
        ax.loglog(lags, np.maximum(real["acf"], 1e-4), c=C[0], label="real"); ax.loglog(lags, np.maximum(sim["acf"], 1e-4), c=C[1], label="twin")
        cv = load("sim_day_curves.pkl")
        if cv is not None:
            a = np.array(cv["acf"]); ax.fill_between(lags, np.maximum(a.min(0), 1e-4), np.maximum(a.max(0), 1e-4), color=C[1], alpha=.2, label="twin day range")
        ax.set_xlabel("lag (events)")
    elif stat == "Signature plot":
        ax.semilogx(ST.SIG_DTS, real["sig"], "o-", c=C[0], label="real"); ax.semilogx(ST.SIG_DTS, sim["sig"], "o-", c=C[1], label="twin"); ax.set_xlabel("sampling interval (s)"); ax.set_ylabel("variance / s")
    elif stat == "Mid returns":
        h = st.selectbox("Horizon (s)", ST.RET_HORIZONS); b = np.arange(-30.5, 31.5); x = .5 * (b[1:] + b[:-1])
        for S, c, l in ((real, C[0], "real"), (sim, C[1], "twin")):
            ax.semilogy(x, np.histogram(S["ret"][h], b, density=True)[0] + 1e-9, c=c, label=f"{l} (kurt {S['kurt'][h]:.1f})")
        ax.set_ylim(1e-5, 1); ax.set_xlabel("ticks")
    elif stat == "Price impact":
        e = ST.SIZE_BINS; ctr = np.sqrt(np.maximum(e[:-1], 50) * np.minimum(e[1:], 4000))
        ax.errorbar(ctr, real["imp_mean"], real["imp_se"], fmt="o-", c=C[0], label="real"); ax.errorbar(ctr, sim["imp_mean"], sim["imp_se"], fmt="s-", c=C[1], label="twin")
        ax.set_xscale("log"); ax.set_xlabel("size"); ax.set_ylabel("ticks")
    else:
        xc = .5 * (ST.IMB_BINS[1:] + ST.IMB_BINS[:-1]); ax.plot(xc, real["imb_mean"], "o-", c=C[0], label="real"); ax.plot(xc, sim["imb_mean"], "s-", c=C[1], label="twin"); ax.set_xlabel("imbalance")
    ax.legend(); ax.set_title(stat); st.pyplot(fig)

with tab3:
    ds = load("ds_experiment.pkl")
    if ds is None: st.info("run scripts/run_ds.py")
    rows = []
    for task, nm in (("A_fill", "A. Fill probability (5 s)"), ("B_direction", "B. Next mid move direction")):
        for m in ("logit", "hgb"):
            r = ds[task][m]
            rows.append({"task": nm, "model": m, "AUC train-twin → test-real": r["twin_on_real"]["auc"],
                         "AUC train-real → test-real": r["real_on_real"]["auc"], "gap": r["gap_auc"],
                         "gap 95% CI": f"[{r['gap_ci95'][0]:+.3f}, {r['gap_ci95'][1]:+.3f}]",
                         "Brier twin→real": r["twin_on_real"]["brier"], "Brier real→real": r["real_on_real"]["brier"]})
    st.dataframe(pd.DataFrame(rows).round(3), width="stretch")
    task = st.radio("Calibration curve", ["A_fill", "B_direction"], horizontal=True)
    fig, ax = plt.subplots(figsize=(5, 4)); ax.plot([0, 1], [0, 1], "k:")
    for key, c in (("twin_on_real", C[1]), ("real_on_real", C[0])):
        r = ds[task]["hgb"][key]; ax.plot(r["cal_pred"], r["cal_obs"], "o-", c=c, label=key)
    ax.set_xlabel("predicted"); ax.set_ylabel("observed"); ax.legend(); st.pyplot(fig)
    st.caption("CIs are bootstrap over test rows only (they do not include variation from re-training or from the choice of days).")

with tab4:
    ag = load("agents_summary.csv")
    if ag is None: st.info("run scripts/run_agents.py")
    else:
        ag = ag.copy(); ag["family"] = np.where(ag.agent.str.startswith("PPO"), "PPO (all seeds)", ag.agent)
        venue = st.selectbox("Venue", ag.venue.unique())
        d = ag[ag.venue == venue]
        st.dataframe(d.drop(columns=["family"]).round(2), width="stretch")
        g = ag.groupby(["family", "venue"]).agg(score=("score_mean", "mean"), lo=("score_mean", "min"), hi=("score_mean", "max")).reset_index()
        fig, ax = plt.subplots(figsize=(8, 4)); venues = list(ag.venue.unique()); w = .25
        for i, fam in enumerate(g.family.unique()):
            q = g[g.family == fam].set_index("venue").loc[venues]
            ax.bar(np.arange(len(venues)) + i * w, q.score, w, yerr=[q.score - q.lo, q.hi - q.score], label=fam, capsize=2)
        ax.set_xticks(np.arange(len(venues)) + w); ax.set_xticklabels(venues); ax.set_ylabel("mean episode score (PnL - inventory penalty)"); ax.axhline(0, c="k", lw=.5); ax.legend(fontsize=7)
        st.pyplot(fig); st.caption("PPO bars show the mean over seeds with min-max whiskers across seeds.")
