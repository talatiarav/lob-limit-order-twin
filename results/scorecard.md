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