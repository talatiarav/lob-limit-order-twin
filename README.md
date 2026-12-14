# lob-twin — a calibrated Hawkes digital twin of a limit order book

A simulator of a stock's limit order book driven by a multivariate Hawkes process, **judged on a pre-registered fidelity
scorecard against held-out days**, then used as a training ground for ML models and a market-making agent that are finally
tested on replayed "real" data to measure the sim-to-real gap.

> ## Data note: simulated reference market, not real exchange data
> The numbers below come from a **simulated reference market** written in LOBSTER file format (`src/synth_market.py`), not from
> real exchange data. It uses a deliberately *different* data-generating process from the twin (two-timescale kernels, a hidden slow
> "meta-order" regime, U-shaped seasonality, spread/depth-dependent intensities, a different placement and cancel rule), so the twin
> is not scored against its own mechanism and fitted parameters can be checked against known truth.
> The results demonstrate the methodology and the code and say nothing about any real security.
> The pipeline reads real LOBSTER files unchanged: put them in `data/raw/` and run `bash run_all.sh`
> (see [Using real LOBSTER data](#using-real-lobster-data)).

## Reproduce

```bash
pip install -r requirements.txt
bash run_all.sh            # ~45 min on 4 cores: tests, fit, scorecard, ML experiment, PPO (250k x5 and 1M x4), replay
streamlit run app.py       # scorecard, "pick a statistic" overlay, ML and agent comparison
```

Everything is seeded; `results/` holds the exact outputs quoted here (`scripts/make_readme.py` rebuilds the tables below from them).

## Layout

```
src/data.py         LOBSTER loader, 6-code event typing, sweep merging, order-preserving tie jitter
src/stats.py        the 8 empirical target statistics (identical code for real and simulated days)
src/hawkes.py       O(n) likelihood (shared beta), per-pair beta, fitting, time-rescaling, seasonality time-change
src/book.py         numba matching engine, price-time priority (also logs LOBSTER-style messages)
src/twin.py         Hawkes clock (Ogata thinning) + book + placement / size / cancel / state-dependence models
src/fidelity.py     scorecard + overlay figures        results/thresholds.json  (pass/fail limits, fixed in advance)
src/fill_model.py   fill-probability and direction models; the twin→real experiment
src/env.py          Gymnasium env, pluggable backend (twin engine or replay)
src/agents.py       Avellaneda–Stoikov (fitted on the twin), PPO training, evaluation
src/replay.py       replay backend on real events with pessimistic / queue / optimistic fill models
src/synth_market.py simulated reference market in LOBSTER format
app.py  notebooks/  tests/  scripts/
```

## Method in one screen

* **Events (6 types):** market buy, market sell, limit buy, limit sell, bid cancel, ask cancel.
  LOBSTER type 4 with `dir = -1` means a resting *sell* was hit, i.e. a **market buy** (code 0) — the classic mapping error; it has a unit test.
  Consecutive type-4 rows with the same timestamp are one sweeping market order and are merged. First/last 15 min are dropped.
  Timestamp ties are broken with ~1e-9 s jitter **that preserves file order**, because book snapshots are order-dependent.
* **Hawkes:** `phi_ij(t) = alpha_ij beta_ij exp(-beta_ij t)`, `alpha` is the branching matrix. L-BFGS-B on log-parameters
  (parallel numba finite-difference gradients), spectral-radius penalty above 0.98, time-rescaling QQ test.
  Intraday seasonality is handled by a deterministic **time change** (fit and simulate in operational time, map back), because a
  stationary Hawkes fitted to a U-shaped day otherwise absorbs the seasonality as spurious excitation.
* **Twin:** Hawkes clock by Ogata thinning (time advances on *every* candidate, accepted or not — regression-tested) → numba matching
  engine → placement model (empirical levels −3…5 with a fitted power-law tail, conditional on spread bucket) → empirical size model
  (round-lot spikes preserved by bootstrap) → cancel model (empirical level, then an order ∝ queue size).
  Twin output goes through **the same loader** as real data (it emits LOBSTER-style messages and snapshots), so statistics are apples to apples.
* **State dependence** (`x = [imbalance, log bid depth, log ask depth, spread]`, frozen between events so thinning stays valid), two variants:
  *baseline* `mu_i m_i(x) + E_i` (as in the brief) and *total* `m_i(x)(mu_i + E_i)`. Fitted by a multinomial partial likelihood of the event type.

## Step 3 — Hawkes fit (3 fit days, in operational time)

| model   |   n_params |    nll |    AIC |    BIC |   rho |   held_out_nll_per_event |   mean_KS_rescaled_in |   mean_KS_rescaled_out |
|:--------|-----------:|-------:|-------:|-------:|------:|-------------------------:|----------------------:|-----------------------:|
| shared  |         43 | 200768 | 401622 | 402097 | 0.449 |                   0.4755 |                 0.036 |                  0.034 |
| pair    |         78 | 197037 | 394231 | 395092 | 0.672 |                   0.4658 |                 0.026 |                  0.033 |

Per-pair β is clearly better in-sample (ΔNLL ≈ 3.7k for 35 extra parameters; AIC and BIC both prefer it) and on held-out likelihood
(0.4755 → 0.4658 nats/event), but the held-out time-rescaling KS is essentially unchanged (0.034 vs 0.033). One of the 36 per-pair β sits on its lower bound (0.05/s) — a very slow kernel that 3 days cannot pin down; the rest are interior (max ≈ 81/s). `figures/hawkes_qq.png` has the QQ plots.

## Step 5 — Fidelity scorecard (the key deliverable)

10 independent simulated days vs the **held-out** real days. Thresholds were written to `results/thresholds.json` at 2026-12-14T00:20:18Z,
**before the first scorecard run**, and not changed. The last two columns are a *real-vs-real* reference: fit days scored against the
held-out days with the same thresholds — the best any model could expect given day-to-day variation. (Held-out = 2 days, so the reference itself is noisy.)

**Twin passes 17/26; real-vs-real reference passes 23/26.**

| group | statistic | metric | value | threshold | passed | real_vs_real | rvr_passed |
|---|---|---|---|---|---|---|---|
| distribution | spread (ticks) | KS | 0.186 | < 0.1 | **FAIL** | 0.004 | PASS |
| distribution | inter-arrival MktBuy | KS | 0.047 | < 0.1 | PASS | 0.011 | PASS |
| distribution | inter-arrival MktSell | KS | 0.055 | < 0.1 | PASS | 0.014 | PASS |
| distribution | inter-arrival LimBuy | KS | 0.039 | < 0.1 | PASS | 0.013 | PASS |
| distribution | inter-arrival LimSell | KS | 0.039 | < 0.1 | PASS | 0.012 | PASS |
| distribution | inter-arrival BidCancel | KS | 0.036 | < 0.1 | PASS | 0.021 | PASS |
| distribution | inter-arrival AskCancel | KS | 0.029 | < 0.1 | PASS | 0.012 | PASS |
| distribution | mid return 1s | KS | 0.047 | < 0.1 | PASS | 0.006 | PASS |
| distribution | mid return 10s | KS | 0.049 | < 0.1 | PASS | 0.019 | PASS |
| distribution | mid return 60s | KS | 0.032 | < 0.1 | PASS | 0.040 | PASS |
| distribution | kurtosis 1s (sim/real) | ratio | 0.416 | in [0.5, 2.0] | **FAIL** | 2.362 | fail |
| distribution | kurtosis 10s (sim/real) | ratio | 0.477 | in [0.5, 2.0] | **FAIL** | 1.594 | PASS |
| distribution | kurtosis 60s (sim/real) | ratio | 0.370 | in [0.5, 2.0] | **FAIL** | 1.109 | PASS |
| rates | event rate MktBuy | rel.err | 0.068 | < 0.1 | PASS | 0.040 | PASS |
| rates | event rate MktSell | rel.err | 0.150 | < 0.1 | **FAIL** | 0.125 | fail |
| rates | event rate LimBuy | rel.err | 0.125 | < 0.1 | **FAIL** | 0.074 | PASS |
| rates | event rate LimSell | rel.err | 0.105 | < 0.1 | **FAIL** | 0.051 | PASS |
| rates | event rate BidCancel | rel.err | 0.077 | < 0.1 | PASS | 0.080 | PASS |
| rates | event rate AskCancel | rel.err | 0.064 | < 0.1 | PASS | 0.071 | PASS |
| curve | signed-flow ACF (lags 1-1000) | nRMSE | 0.808 | < 0.2 | **FAIL** | 0.060 | PASS |
| curve | book shape (top 5, both sides) | nRMSE | 0.050 | < 0.2 | PASS | 0.122 | PASS |
| curve | signature plot | nRMSE | 0.430 | < 0.2 | **FAIL** | 0.168 | PASS |
| impact | price impact vs size (shape) | Spearman | 1.000 | > 0.8 | PASS | 1.000 | PASS |
| impact | price impact vs size (level) | nRMSE | 0.230 | < 0.3 | PASS | 0.330 | fail |
| impact | imbalance vs next move (shape) | Spearman | 1.000 | > 0.8 | PASS | 1.000 | PASS |
| impact | imbalance vs next move (level) | nRMSE | 0.100 | < 0.3 | PASS | 0.123 | PASS |

![spread and book](figures/spread_book.png)
![acf, signature, returns](figures/acf_signature_returns.png)
![impact and imbalance](figures/impact_imbalance.png)

### What fails, and why (honestly)

* **Signed-flow ACF (nRMSE 0.81) and signature plot (0.43) — structural.** The generator has a slow hidden order-flow regime
  (meta-orders), so real signed flow keeps a ~0.03 autocorrelation at lag 1000 and realised variance *rises* with horizon (momentum).
  A short-memory exponential Hawkes forgets within ~30 events and its signature plot is flat. This is the known weakness of exponential kernels;
  the fix would be power-law / many-exponential kernels or an explicit latent-flow state. It is not something threshold-tuning should hide.
* **Kurtosis ratios (0.37–0.48 vs the 0.5–2 band) — same cause:** fewer extreme moves than the market at every horizon.
* **Spread KS 0.19:** per-event spread transitions match the data (checked on the fit days), but the stationary spread is wider:
  one-tick share ≈ 58% vs 76%. The state model's restoring force on limit-order flow is too weak.
* **Event rates (MktSell, LimBuy, LimSell, 10–15% off; the other three pass):** partly day-to-day noise — the real-vs-real reference misses MktSell by 12.5% too.
* **Passes:** inter-arrival distributions, 1/10/60 s return distributions (KS ≤ 0.055), book shape, and the *shape* of price impact and of the
  imbalance→move relation (Spearman 1.0). Impact *level* passes at 0.23 nRMSE (the real-vs-real reference does not, 0.33).

### Ablation (same held-out days, same thresholds)

| variant                               |   passed |   total | distribution_pass   | rates_pass   | curve_pass   | impact_pass   |
|:--------------------------------------|---------:|--------:|:--------------------|:-------------|:-------------|:--------------|
| MAIN: per-pair beta + state(total)    |       17 |      26 | 9/13                | 3/6          | 1/3          | 4/4           |
| shared beta + state(total)            |       18 |      26 | 9/13                | 4/6          | 1/3          | 4/4           |
| per-pair beta + state(baseline, spec) |       15 |      26 | 9/13                | 1/6          | 1/3          | 4/4           |
| per-pair beta, no state dependence    |       20 |      26 | 11/13               | 5/6          | 0/3          | 4/4           |

Two things to take from this, neither flattering to the "extension":
1. **The state-dependent variants do not improve the scorecard — the no-state twin passes more checks (20 vs 17).** State dependence helps
   the *book* (without it the one-tick spread share is ~33%, with it ~58% on fit days) but costs rate accuracy; the pass count rewards the latter.
2. Applying the multiplier to the **baseline only, as specified in the brief, was the worst variant (15/26)**: most limit/cancel intensity
   is excitation, so a baseline-only multiplier is too weak a restoring force. Multiplying the whole intensity is better.

The "main" variant (per-pair β + state-total) was fixed as the headline *before* seeing results; The best-scoring variant was not swapped in after the fact.
All downstream work (ML, agents) uses the main variant.

## Step 6 — Does a model trained in the twin work on real data?

Train on 10 twin days, test on the held-out real days; compare with training on the real fit days. Fill model: limit order at the touch, filled
within 5 s under a queue-depletion model with pro-rata cancels (labelled identically on real and twin streams). Gap = AUC(real-trained) − AUC(twin-trained).

| task                               | model   |   AUC twin→real |   AUC real→real |   gap | gap 95% CI       |   AUC twin→twin |   Brier twin→real |   Brier real→real | block-CV AUC (real held-out)   |
|:-----------------------------------|:--------|----------------:|----------------:|------:|:-----------------|----------------:|------------------:|------------------:|:-------------------------------|
| A fill prob. (5 s, limit at touch) | logit   |           0.735 |           0.762 | 0.027 | [+0.024, +0.030] |           0.758 |             0.211 |             0.192 | 0.736±0.044                    |
| A fill prob. (5 s, limit at touch) | hgb     |           0.737 |           0.772 | 0.035 | [+0.031, +0.038] |           0.759 |             0.21  |             0.188 | 0.741±0.044                    |
| B next mid-move sign               | logit   |           0.663 |           0.669 | 0.006 | [+0.004, +0.008] |           0.651 |             0.23  |             0.229 | 0.668±0.018                    |
| B next mid-move sign               | hgb     |           0.679 |           0.694 | 0.015 | [+0.012, +0.019] |           0.663 |             0.225 |             0.22  | 0.684±0.022                    |

* **The AUC gap is small: 0.027–0.035 for fill probability, 0.006–0.015 for direction.** Ranking information transfers; the twin is a usable training ground for these models.
* **Calibration does not transfer as well as ranking:** the twin's fill base rate is 0.49 vs 0.39 on the real held-out days, and the Brier score is worse
  (0.211 vs 0.192 logit). A twin-trained fill model would need recalibration before being used for decisions.
* CIs are bootstrap over test rows only; they exclude variation from retraining and from the choice of days (2 held-out days).
* "block-CV" is time-blocked cross-validation inside the held-out days (in-distribution reference).

## Steps 7–8 — Market maker: twin vs replay

* **AS baseline**, parameters fitted on the *twin only*: mid-price variance σ² = 0.69 ticks²/s, arrival-rate decay k = 0.98; risk aversion γ = 0.002 picked by grid search on twin training episodes.
  For reference, σ² measured on a real fit day is **1.00** — the twin under-states volatility by about a third.
* **RL:** PPO (SB3, MLP 64×64), state = inventory, imbalance, spread, queue position of own quotes, time to close; action = bid/ask offsets 0–3 ticks or off;
  reward = Δ mark-to-market − φ·inventory² (φ = 0.002/step, units tick·lots, 1 lot = 100 sh, inventory capped at ±10). 5 seeds × 250k steps, plus a 4-seed × 1M-step sensitivity run.
* 300 s episodes, 100 per venue, identical seeds for every agent (paired comparisons). "score" = PnL − the same inventory penalty PPO optimises. "adverse" = mid move against the fill over 5 s (ticks/fill).

### 250k steps × 5 seeds

| venue              | agent                 | score (PnL - inv. penalty)   |   PnL |   Sharpe/ep |   mean |inv| (lots) |   fills/ep |   adverse (ticks/fill) |
|:-------------------|:----------------------|:-----------------------------|------:|------------:|--------------------:|-----------:|-----------------------:|
| twin               | Avellaneda-Stoikov    | +13.7 ± 2.3                  |  15.4 |        0.67 |                 1.3 |         36 |                   0.11 |
| twin               | Quote-at-touch        | -3.2 ± 4.4                   |  10   |        0.25 |                 3.7 |         83 |                   0.03 |
| twin               | PPO (mean of 5 seeds) | -17.6  [seeds -29 .. +8]     |  22.2 |        0.25 |                 7.2 |         20 |                   0.04 |
| replay-pessimistic | Avellaneda-Stoikov    | -48.5 ± 10.7                 | -41.3 |       -0.4  |                 2.5 |         22 |                   0.18 |
| replay-pessimistic | Quote-at-touch        | -118.2 ± 17.1                | -94.4 |       -0.58 |                 5.2 |         35 |                   0.17 |
| replay-pessimistic | PPO (mean of 5 seeds) | -62.4  [seeds -78 .. -48]    | -44.6 |       -0.31 |                 4.1 |         14 |                   0.18 |
| replay-queue       | Avellaneda-Stoikov    | -46.5 ± 10.4                 | -39.8 |       -0.4  |                 2.4 |         25 |                   0.18 |
| replay-queue       | Quote-at-touch        | -124.5 ± 17.5                | -98.6 |       -0.59 |                 5.5 |         43 |                   0.15 |
| replay-queue       | PPO (mean of 5 seeds) | -62.9  [seeds -82 .. -45]    | -42.5 |       -0.28 |                 4.5 |         15 |                   0.17 |
| replay-optimistic  | Avellaneda-Stoikov    | -27.6 ± 10.5                 | -18.3 |       -0.18 |                 2.9 |         47 |                   0.11 |
| replay-optimistic  | Quote-at-touch        | -123.0 ± 17.3                | -88.3 |       -0.53 |                 6.8 |         81 |                   0.07 |
| replay-optimistic  | PPO (mean of 5 seeds) | -64.4  [seeds -81 .. -35]    | -29.9 |       -0.17 |                 6.6 |         24 |                   0.1  |

### 1M steps × 4 seeds (training-budget sensitivity)

| venue        | agent                 | score (PnL - inv. penalty)   |   PnL |   Sharpe/ep |   mean |inv| (lots) |   fills/ep |   adverse (ticks/fill) |
|:-------------|:----------------------|:-----------------------------|------:|------------:|--------------------:|-----------:|-----------------------:|
| twin         | Avellaneda-Stoikov    | +13.7 ± 2.3                  |  15.4 |        0.67 |                 1.3 |         36 |                   0.11 |
| twin         | Quote-at-touch        | -3.2 ± 4.4                   |  10   |        0.25 |                 3.7 |         83 |                   0.03 |
| twin         | PPO (mean of 4 seeds) | -18.2  [seeds -22 .. -11]    |  15.9 |        0.17 |                 6.3 |         19 |                   0.03 |
| replay-queue | Avellaneda-Stoikov    | -46.5 ± 10.4                 | -39.8 |       -0.4  |                 2.4 |         25 |                   0.18 |
| replay-queue | Quote-at-touch        | -124.5 ± 17.5                | -98.6 |       -0.59 |                 5.5 |         43 |                   0.15 |
| replay-queue | PPO (mean of 4 seeds) | -78.2  [seeds -96 .. -63]    | -56.2 |       -0.35 |                 4.6 |         14 |                   0.19 |

### Findings

1. **RL did not beat Avellaneda–Stoikov, in the twin or in replay.** In the twin, AS scores +13.7; four of five PPO seeds are 34–42 points worse and the fifth is statistically tied (−5.7 ± 8.7).
   Quadrupling the training budget (1M steps) does not change that (all 4 seeds 25–36 worse in the twin). Some PPO seeds earn *more raw PnL* than AS
   (e.g. +39 vs +15 in the twin) but by carrying several times the inventory (mean |inv| 4–9 lots vs 1.3), which the penalty charges for. PPO hyperparameters, reward scale and φ were not tuned, and
   the reason it fails to learn inventory control has not been established; "RL loses" here means "this PPO setup loses", not "RL cannot".
   Since RL never wins in the twin, "does the RL win survive replay?" has no win to carry over.
2. **There is a large sim-to-real gap, and it is the twin's, not the replay's.** AS goes from +13.7 in the twin to **−46** under queue-model replay; quote-at-touch from −3 to −124.
   All three fill models lose money for AS (pessimistic −48.5, queue −46.5, optimistic −27.6), so the loss is not an artefact of optimistic fills.
3. **Control experiment (`scripts/replay_validation.py`): the replay adapter itself is not biased much.** Feeding *twin-generated* days through the replay adapter
   (same market model, so only replay mechanics differ) gives:

| venue                                     | agent              |   score |   pnl |   fills |
|:------------------------------------------|:-------------------|--------:|------:|--------:|
| twin engine (own orders in book)          | Avellaneda-Stoikov |    13.7 |  15.6 |    37.7 |
| twin engine (own orders in book)          | Quote-at-touch     |   -10.8 |   2.8 |    81.3 |
| twin engine (own orders in book)          | PPO                |   -26.9 |  11.8 |    20.2 |
| replay adapter on TWIN days [pessimistic] | Avellaneda-Stoikov |     7.4 |   9.9 |    32.8 |
| replay adapter on TWIN days [pessimistic] | Quote-at-touch     |   -16.8 |  -5.2 |    55   |
| replay adapter on TWIN days [pessimistic] | PPO                |   -16.7 |   6.6 |    17.7 |
| replay adapter on TWIN days [queue]       | Avellaneda-Stoikov |    10.6 |  13   |    35.7 |
| replay adapter on TWIN days [queue]       | Quote-at-touch     |   -10.7 |   0.3 |    66   |
| replay adapter on TWIN days [queue]       | PPO                |   -18.3 |   7.8 |    18.4 |
| replay adapter on TWIN days [optimistic]  | Avellaneda-Stoikov |    66.1 |  69   |    73   |
| replay adapter on TWIN days [optimistic]  | Quote-at-touch     |    51.4 |  66.4 |   129.4 |
| replay adapter on TWIN days [optimistic]  | PPO                |   -12.4 |  28   |    30.2 |

   AS: +13.7 in the engine vs +10.6 (queue) / +7.4 (pessimistic) under replay, the same ordering of agents, and the optimistic variant as a loose upper bound (+66).
   So the −46 on real-style days is a model gap, not a replay-mechanics artefact.
4. **What explains the gap (evidence, not proof):** (i) the twin's mid-price variance is a third too low (σ² above); (ii) it lacks the persistent order-flow regime (ACF and
   signature-plot failures), so after a fill the price keeps moving against the maker more often than in the twin — adverse selection per fill is 0.18 ticks on real-style days vs 0.11 in the twin;
   (iii) the fill model bounds do not change the sign. The agents were never exposed to flow momentum in training. No causal ablation was run (e.g. retrain after adding a latent
   regime to the twin), so (i)–(ii) are the most likely, not the only, explanation.

## Using real LOBSTER data

1. Request the ticker/days at lobsterdata.com (message and orderbook files, same number of levels; 10 is assumed, ≥5 works). Do **not** commit them (`data/raw/` is git-ignored).
2. Put `<TICKER>_<YYYY-MM-DD>_34200000_57600000_message_10.csv` and `..._orderbook_10.csv` in `data/raw/`.
3. `bash run_all.sh` — it uses `data/raw/` automatically. The first 3 days (chronologically) are fit, the rest held out. Use ≥ 5 days so there are ≥ 2 held-out days.
4. Check `tick` in `src/data.py` (`100` = $0.01 in LOBSTER units; change for other tick sizes) and the data-source banner in `app.py` (it turns off once `data/raw` is populated).

## Limitations

* Simulated reference data only (see the data note at the top). One "ticker", 3 fit days, 2 held-out days: scorecard noise is non-trivial, as the real-vs-real column shows.
* The twin has no long memory and no latent regime; it under-states volatility and momentum.
* Placement/size/cancel models are marginal empirical distributions; no dependence on queue size, time of day, or recent flow beyond the Hawkes clock and 4 state features.
* The twin's seasonality is handled in the scorecard runs but the RL environment runs at the average rate (no time of day).
* Replay has **no market impact from our own orders** and approximates queue position, so its fills are optimistic; the pessimistic/optimistic variants bound this but do not remove it.
  The twin engine lets the agent's quotes affect the book mechanically, but background flow does not *react* to the agent.
* Hawkes gradients are finite-difference (analytic gradients would be faster); per-pair β is weakly identified in places.
* RL: one algorithm, one reward, no hyperparameter search; 5 (250k) / 4 (1M) seeds.
* ML CIs ignore retraining variance. The fill-label queue model is the same on both sides but is itself an approximation.

## Tests

`pytest -q tests` (17): matching-engine price-time priority and conservation, LOBSTER typing (incl. the `dir = -1` convention) and tie-jitter,
Hawkes likelihood vs a hand-computed case and vs the per-pair implementation, **thinning vs Poisson (α = 0), mean rate under excitation, and the rejected-candidate time-advance regression**,
replay fill-model ordering (pessimistic ≤ queue ≤ optimistic), AS reservation-price behaviour, and an environment PnL accounting identity.
