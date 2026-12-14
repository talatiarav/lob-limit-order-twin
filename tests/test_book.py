import numpy as np
from src.book import Book


def mk():
    b = Book(1000, 5000, 512)
    b.add(0.0, 0, 200, 100); b.add(0.0, 1, 202, 100)
    return b


def test_price_priority_and_time_priority():
    b = Book(1000, 5000, 512)
    b.add(0.0, 1, 205, 50)       # o0 ask 205
    o1 = b.add(0.1, 1, 203, 30)  # o1 ask 203 (better price, later)
    o2 = b.add(0.2, 1, 203, 40)  # o2 same price, later still
    b.add(0.3, 0, 200, 10)
    assert b.best_ask == 203
    filled, last = b.market(1.0, 1, 50)
    assert filled == 50 and last == 203
    # o1 (earlier at 203) fully consumed first, then 20 of o2; 205 untouched
    assert b.ORD[o1, 6] == 0
    assert b.ORD[o2, 1] == 20
    assert b.level_qty(1, 205) == 50


def test_fifo_queue_order_preserved_after_cancel():
    b = mk()
    a = b.add(1.0, 0, 200, 10); c = b.add(2.0, 0, 200, 20)
    assert b.queue(0, 200) == [0, a, c]
    b.cancel(3.0, a)
    assert b.queue(0, 200) == [0, c]
    assert b.level_qty(0, 200) == 120


def test_partial_cancel_keeps_priority():
    b = mk()
    a = b.add(1.0, 0, 200, 100)
    b.cancel(2.0, 0, 40)               # partial on first order
    assert b.queue(0, 200)[0] == 0 and b.ORD[0, 1] == 60 and b.level_qty(0, 200) == 160


def test_sweep_multiple_levels_and_best_update():
    b = mk()
    b.add(1.0, 1, 203, 100)
    filled, last = b.market(2.0, 1, 150)
    assert filled == 150 and last == 203 and b.best_ask == 203
    assert b.level_qty(1, 202) == 0 and b.level_qty(1, 203) == 50


def test_execution_log_direction_convention():
    b = mk()
    b.market(1.0, 1, 10)   # buy market order lifts the ask
    row = b.MSG[b.META[3] - 1]
    assert row[1] == 4 and row[5] == -1          # resting SELL executed
    b.market(2.0, 0, 10)   # sell market order hits the bid
    row = b.MSG[b.META[3] - 1]
    assert row[1] == 4 and row[5] == 1


def test_no_crossing_and_conservation():
    b = mk()
    assert b.add(1.0, 0, 202, 10) == -1   # bid at ask would cross
    assert b.add(1.0, 1, 200, 10) == -1
    tot = b.level_qty(0, 200) + b.level_qty(1, 202)
    f, _ = b.market(2.0, 0, 30)
    assert f == 30 and b.level_qty(0, 200) == 70 and tot == 200
