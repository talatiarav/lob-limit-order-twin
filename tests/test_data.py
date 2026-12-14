import numpy as np, pandas as pd
from src.data import build_day, jitter_times


def _mk():
    # tiny hand-made LOBSTER fragment: bid 100x? ask 102
    rows = [  # time,type,id,size,price,dir
        (34200 + 1000.0, 1, 1, 100, 10000, 1),
        (34200 + 1000.5, 4, 7, 40, 10200, -1),     # buy MO lifts resting sell id7
        (34200 + 1000.5, 4, 8, 60, 10300, -1),     # same timestamp: sweep -> merged
        (34200 + 1001.0, 4, 1, 30, 10000, 1),      # sell MO hits the bid
        (34200 + 1002.0, 2, 1, 20, 10000, 1),      # partial cancel on bid
        (34200 + 1003.0, 3, 1, 50, 10000, 1),      # delete bid
        (34200 + 1004.0, 1, 9, 10, 10200, -1)]
    msg = pd.DataFrame(rows, columns=["time", "type", "id", "size", "price", "dir"])
    snap = np.tile(np.array([10200, 100, 10000, 100] + [9999999999, 0, -9999999999, 0] * 9), (len(msg), 1))
    return msg, snap


def test_typing_and_merge():
    msg, snap = _mk()
    d = build_day(msg, snap, "x", trim=0)
    codes = d.ev["code"].tolist()
    assert codes == [2, 0, 1, 4, 4, 3]           # sweep merged into ONE market buy
    assert d.ev["size"].iloc[1] == 100 and d.ev["n_rows"].iloc[1] == 2
    # direction convention: dir -1 execution => market BUY (code 0)
    assert d.ev.loc[d.ev.code == 0, "dir"].iloc[0] == -1


def test_jitter_preserves_order_and_breaks_ties():
    t = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0])
    j = jitter_times(t, 1)
    assert np.all(np.diff(j) > 0) and np.abs(j - t).max() < 1e-7
