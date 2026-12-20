from scripts.copy_test import Book, batch_result, group_fills


def f(t, side, sz, start, px=100.0, coin="BTC"):
    return {"time": t, "coin": coin, "side": side, "sz": str(sz), "startPosition": str(start), "px": str(px)}


def test_batch_chain_any_order():
    # one sell order split into 3 fills at the same ms, listed out of order
    g = [f(1, "A", 2, -1), f(1, "A", 1, 0), f(1, "A", 0.5, -3)]
    final, vwap = batch_result(g)
    assert abs(final - -3.5) < 1e-9
    assert vwap == 100.0


def test_group_fills_by_time_and_coin():
    fs = [f(2, "B", 1, 0), f(1, "B", 1, 0, coin="ETH"), f(2, "B", 1, 1)]
    groups = group_fills(fs)
    assert [k for k, _ in groups] == [(1, "ETH"), (2, "BTC")]


def test_buy_only_cannot_spend_more_than_cash():
    b = Book(long_only=True)
    b.set_target("BTC", 10.0, 100.0)          # wants £1,000 of BTC with £60
    assert b.pos["BTC"] * 100 <= 60
    assert b.cash >= -1e-9


def test_leveraged_copy_is_wiped_at_zero():
    b = Book(long_only=False)
    b.set_target("BTC", 3.0, 100.0)           # £300 long on £60: 5x
    import scripts.copy_test as ct
    old = ct.price_at
    ct.price_at = lambda c, t, s, e: 75.0
    try:
        assert b.equity(0, 0, 0) == 0.0 and b.wiped
    finally:
        ct.price_at = old
