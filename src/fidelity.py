"""Fidelity scorecard: twin vs HELD-OUT real days, with thresholds fixed in advance
(results/thresholds.json).  A 'real-vs-real' reference column (fit days vs held-out
days) shows the best score any model could expect given day-to-day variation."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats as ST
from .data import CODE_NAMES

THR_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "thresholds.json")


def thresholds():
    return json.load(open(THR_PATH))


def ks(a, b):
    return float(sps.ks_2samp(a, b).statistic)


def nrmse(sim, real):
    sim, real = np.asarray(sim, float), np.asarray(real, float)
    ok = np.isfinite(sim) & np.isfinite(real)
    return float(np.sqrt(np.mean((sim[ok] - real[ok]) ** 2)) / np.sqrt(np.mean(real[ok] ** 2)))


def spearman(a, b, n_a, n_b, minc):
    ok = np.isfinite(a) & np.isfinite(b) & (n_a >= minc) & (n_b >= minc)
    if ok.sum() < 3:
        return np.nan
    return float(sps.spearmanr(a[ok], b[ok])[0])


LOGLAGS = np.unique(np.round(np.logspace(0, np.log10(ST.ACF_MAXLAG), 30)).astype(int))


def compare(real, other, thr):
    """-> list of row dicts comparing `other` (sim or reference) against `real`."""
    rows = []

    def add(group, name, metric, value, kind, limit, passed=None, limit_str=None):
        if passed is None:
            passed = (value < limit) if kind == "max" else (value > limit)
        rows.append(dict(group=group, statistic=name, metric=metric, value=float(value),
                         threshold=limit_str or (f"< {limit}" if kind == "max" else f"> {limit}"),
                         passed=bool(passed)))

    add("distribution", "spread (ticks)", "KS", ks(other["spread_samples"], real["spread_samples"]), "max", thr["ks_max"])
    for k in range(6):
        add("distribution", f"inter-arrival {CODE_NAMES[k]}", "KS",
            ks(other["interarrival"][k], real["interarrival"][k]), "max", thr["ks_max"])
    for h in ST.RET_HORIZONS:
        add("distribution", f"mid return {h}s", "KS", ks(other["ret"][h], real["ret"][h]), "max", thr["ks_max"])
    for h in ST.RET_HORIZONS:
        r = other["kurt"][h] / real["kurt"][h]
        lo, hi = thr["kurtosis_ratio_range"]
        add("distribution", f"kurtosis {h}s (sim/real)", "ratio", r, "max", hi, passed=lo <= r <= hi,
            limit_str=f"in [{lo}, {hi}]")
    for k in range(6):
        e = abs(other["rates"][k] - real["rates"][k]) / real["rates"][k]
        add("rates", f"event rate {CODE_NAMES[k]}", "rel.err", e, "max", thr["rate_rel_err_max"])
    add("curve", "signed-flow ACF (lags 1-1000)", "nRMSE",
        nrmse(other["acf"][LOGLAGS - 1], real["acf"][LOGLAGS - 1]), "max", thr["curve_nrmse_max"])
    add("curve", "book shape (top 5, both sides)", "nRMSE",
        nrmse(np.r_[other["book_bid"], other["book_ask"]], np.r_[real["book_bid"], real["book_ask"]]),
        "max", thr["curve_nrmse_max"])
    add("curve", "signature plot", "nRMSE", nrmse(other["sig"], real["sig"]), "max", thr["curve_nrmse_max"])
    mc = thr["min_bin_count"]
    add("impact", "price impact vs size (shape)", "Spearman",
        spearman(other["imp_mean"], real["imp_mean"], other["imp_n"], real["imp_n"], mc), "min", thr["rank_corr_min"])
    ok = (other["imp_n"] >= mc) & (real["imp_n"] >= mc)
    add("impact", "price impact vs size (level)", "nRMSE",
        nrmse(other["imp_mean"][ok], real["imp_mean"][ok]), "max", thr["impact_nrmse_max"])
    add("impact", "imbalance vs next move (shape)", "Spearman",
        spearman(other["imb_mean"], real["imb_mean"], other["imb_n"], real["imb_n"], mc), "min", thr["rank_corr_min"])
    ok = (other["imb_n"] >= mc) & (real["imb_n"] >= mc)
    add("impact", "imbalance vs next move (level)", "nRMSE",
        nrmse(other["imb_mean"][ok], real["imb_mean"][ok]), "max", thr["impact_nrmse_max"])
    return rows


def scorecard(real, sim, ref=None):
    thr = thresholds()
    df = pd.DataFrame(compare(real, sim, thr))
    if ref is not None:
        r = pd.DataFrame(compare(real, ref, thr))
        df["real_vs_real"] = r["value"].values
        df["rvr_passed"] = r["passed"].values
    return df


def to_markdown(df):
    cols = ["group", "statistic", "metric", "value", "threshold", "passed"] + \
           [c for c in ("real_vs_real", "rvr_passed") if c in df.columns]
    out = df[cols].copy()
    out["value"] = out["value"].map(lambda v: f"{v:.3f}")
    if "real_vs_real" in out:
        out["real_vs_real"] = out["real_vs_real"].map(lambda v: f"{v:.3f}")
        out["rvr_passed"] = out["rvr_passed"].map(lambda b: "PASS" if b else "fail")
    out["passed"] = out["passed"].map(lambda b: "PASS" if b else "**FAIL**")
    hdr = "| " + " | ".join(out.columns) + " |\n|" + "|".join(["---"] * len(out.columns)) + "|\n"
    return hdr + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in out.values)


# ------------------------------------------------------------------ plots
def _band(days, fn):
    arr = np.array([fn(d) for d in days])
    return arr.mean(0), arr.std(0)


def overlay_figures(real, sim, sim_days, real_days, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    C = dict(real="#1f77b4", sim="#ff7f0e")
    paths = {}

    def save(fig, name):
        p = os.path.join(outdir, name)
        fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); paths[name] = p

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    k = np.arange(1, 11)
    w = 0.38
    ax[0].bar(k - w / 2, real["spread_pmf"], w, label="real (held-out)", color=C["real"])
    ax[0].bar(k + w / 2, sim["spread_pmf"], w, label="twin", color=C["sim"])
    ax[0].set_yscale("log"); ax[0].set_xlabel("spread (ticks)"); ax[0].set_title("Spread distribution"); ax[0].legend()
    lv = np.arange(1, 6)
    ax[1].plot(lv, real["book_bid"], "o-", c=C["real"], label="real bid"); ax[1].plot(lv, real["book_ask"], "s--", c=C["real"], label="real ask")
    ax[1].plot(lv, sim["book_bid"], "o-", c=C["sim"], label="twin bid"); ax[1].plot(lv, sim["book_ask"], "s--", c=C["sim"], label="twin ask")
    ax[1].set_xlabel("level"); ax[1].set_title("Average book shape"); ax[1].legend(fontsize=7)
    save(fig, "spread_book.png")

    fig, axs = plt.subplots(2, 3, figsize=(11, 6))
    for k, ax in enumerate(axs.ravel()):
        for S, c, lab in ((real, C["real"], "real"), (sim, C["sim"], "twin")):
            x = np.sort(S["interarrival"][k]); y = 1 - np.arange(1, len(x) + 1) / len(x)
            sel = np.linspace(0, len(x) - 2, 400).astype(int)
            ax.loglog(np.maximum(x[sel], 1e-6), y[sel], c=c, label=lab)
        ax.set_title(CODE_NAMES[k], fontsize=9); ax.set_xlabel("inter-arrival (s)"); ax.set_ylabel("CCDF")
    axs[0, 0].legend()
    save(fig, "interarrival.png")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    lags = np.arange(1, ST.ACF_MAXLAG + 1)
    m, s = _band(sim_days, ST.signed_flow_acf)
    ax[0].loglog(lags, np.maximum(real["acf"], 1e-4), c=C["real"], label="real")
    ax[0].loglog(lags, np.maximum(m, 1e-4), c=C["sim"], label="twin (mean of days)")
    ax[0].fill_between(lags, np.maximum(m - s, 1e-4), np.maximum(m + s, 1e-4), color=C["sim"], alpha=.2)
    ax[0].set_title("Signed market-order-flow ACF"); ax[0].set_xlabel("lag (events)"); ax[0].legend()
    m, s = _band(sim_days, ST.signature)
    ax[1].semilogx(ST.SIG_DTS, real["sig"], "o-", c=C["real"], label="real")
    ax[1].semilogx(ST.SIG_DTS, m, "o-", c=C["sim"], label="twin"); ax[1].fill_between(ST.SIG_DTS, m - s, m + s, color=C["sim"], alpha=.2)
    ax[1].set_title("Signature plot"); ax[1].set_xlabel("sampling interval (s)"); ax[1].set_ylabel("realised variance / s (ticks²)")
    for h, c in zip(ST.RET_HORIZONS, ["#2ca02c", "#9467bd", "#8c564b"]):
        r1, r2 = real["ret"][h], sim["ret"][h]
        b = np.arange(-30.5, 31.5); x = 0.5 * (b[1:] + b[:-1])
        ax[2].semilogy(x, np.histogram(r1, b, density=True)[0] + 1e-9, c=c, label=f"real {h}s")
        ax[2].semilogy(x, np.histogram(r2, b, density=True)[0] + 1e-9, c=c, ls="--", label=f"twin {h}s")
    ax[2].set_ylim(1e-5, 1); ax[2].set_title("Mid-price returns (ticks)"); ax[2].legend(fontsize=6)
    save(fig, "acf_signature_returns.png")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ctr = np.sqrt(np.maximum(ST.SIZE_BINS[:-1], 50) * np.minimum(ST.SIZE_BINS[1:], 4000))
    ax[0].errorbar(ctr, real["imp_mean"], real["imp_se"], fmt="o-", c=C["real"], label="real", capsize=2)
    ax[0].errorbar(ctr * 1.04, sim["imp_mean"], sim["imp_se"], fmt="s-", c=C["sim"], label="twin", capsize=2)
    ax[0].set_xscale("log"); ax[0].set_xlabel("market order size"); ax[0].set_ylabel(f"signed mid move after {ST.IMPACT_SEC:.0f}s (ticks)")
    ax[0].set_title("Price impact"); ax[0].legend()
    xc = 0.5 * (ST.IMB_BINS[1:] + ST.IMB_BINS[:-1])
    ax[1].plot(xc, real["imb_mean"], "o-", c=C["real"], label="real"); ax[1].plot(xc, sim["imb_mean"], "s-", c=C["sim"], label="twin")
    ax[1].set_xlabel("queue imbalance (bid1-ask1)/(bid1+ask1)"); ax[1].set_ylabel("mean next-1s mid move (ticks)")
    ax[1].set_title("Imbalance vs next move"); ax[1].legend()
    save(fig, "impact_imbalance.png")
    return paths
