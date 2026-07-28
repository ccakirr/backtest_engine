"""The portfolio owns the money, so its accounting has to be exact.

Cash, average price and realized PnL are checked against hand-computed
numbers rather than against the implementation's own arithmetic, and the
sizing rules are pinned so a change to Kelly or the position cap shows up
as a failing test instead of a quietly different equity curve.
"""

import pandas as pd
import pytest

from backtest_engine.events.types import (
	EventQueue,
	FillEvent,
	MarketEvent,
	OrderEvent,
	SignalEvent,
)
from backtest_engine.portfolio.portfolio import Portfolio, Position

TS = pd.Timestamp("2023-01-02")


def bar(close=100.0, open_=100.0, high=101.0, low=99.0, volume=1_000.0):
	return pd.Series(
		{"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume}
	)


def new_portfolio(capital=100_000.0, **kwargs):
	return Portfolio(EventQueue(), initial_capital=capital, **kwargs)


def fill(ticker="TEST", quantity=10.0, direction=1, price=100.0, commission=0.0, ts=TS):
	return FillEvent(
		timestamp=ts,
		ticker=ticker,
		quantity=quantity,
		direction=direction,
		fill_price=price,
		commission=commission,
	)


# --------------------------------------------------------------------------
# Construction
# --------------------------------------------------------------------------

def test_starts_flat_and_fully_funded():
	portfolio = new_portfolio(50_000.0)

	assert portfolio.cash == 50_000.0
	assert portfolio.equity == 50_000.0
	assert portfolio.positions == {}
	assert portfolio.equity_curve().empty
	assert portfolio.trade_log().empty


@pytest.mark.parametrize("capital", [0.0, -1.0])
def test_non_positive_capital_rejected(capital):
	with pytest.raises(ValueError):
		Portfolio(EventQueue(), initial_capital=capital)


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.01, 2.0])
def test_max_position_fraction_must_be_in_zero_one(fraction):
	with pytest.raises(ValueError):
		Portfolio(EventQueue(), max_position_fraction=fraction)


@pytest.mark.parametrize("multiplier", [0.0, -0.5, 1.5])
def test_kelly_multiplier_must_be_in_zero_one(multiplier):
	with pytest.raises(ValueError):
		Portfolio(EventQueue(), kelly_multiplier=multiplier)


def test_boundary_of_one_is_allowed():
	# The bounds are (0, 1]; exactly 1.0 means "all in", which is legal.
	portfolio = Portfolio(EventQueue(), max_position_fraction=1.0, kelly_multiplier=1.0)
	assert portfolio.max_position_fraction == 1.0
	assert portfolio.kelly_multiplier == 1.0


# --------------------------------------------------------------------------
# Position
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
	"quantity, expected",
	[(5.0, 1), (-5.0, -1), (0.0, 0)],
)
def test_position_direction_follows_sign(quantity, expected):
	position = Position("TEST", quantity, 100.0, TS)
	assert position.direction == expected


def test_position_defaults_to_no_realized_pnl():
	assert Position("TEST", 1.0, 100.0, TS).realized_pnl == 0.0


# --------------------------------------------------------------------------
# Sizing
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
	"strength, expected",
	[
		(0.0, 0.50),      # no conviction is a coin flip
		(1.0, 0.65),      # full conviction caps at 65%
		(0.5, 0.575),
		(-3.0, 0.50),     # clamped from below
		(9.0, 0.65),      # clamped from above
	],
)
def test_strength_maps_onto_a_bounded_win_probability(strength, expected):
	assert Portfolio.strength_to_win_probability(strength) == pytest.approx(expected)


def test_kelly_fraction_is_the_scaled_even_money_edge():
	portfolio = new_portfolio(kelly_multiplier=0.25)

	# p = 0.65 -> full Kelly = 2p - 1 = 0.30 -> quarter Kelly = 0.075
	assert portfolio.calculate_kelly_fraction(1.0) == pytest.approx(0.075)


def test_zero_strength_means_no_edge_and_no_bet():
	portfolio = new_portfolio()
	# p = 0.50 -> full Kelly = 0 -> nothing to allocate.
	assert portfolio.calculate_kelly_fraction(0.0) == 0.0


def test_kelly_fraction_is_never_negative():
	portfolio = new_portfolio()
	assert portfolio.calculate_kelly_fraction(-5.0) == 0.0


def test_known_win_probability_is_used_instead_of_strength():
	portfolio = new_portfolio(kelly_multiplier=0.25)

	# p = 0.58 -> full Kelly = 0.16 -> quarter Kelly = 0.04. The strength
	# argument is deliberately tiny: it must not influence the result.
	assert portfolio.calculate_kelly_fraction(
		0.01, win_probability=0.58
	) == pytest.approx(0.04)


def test_known_win_probability_sizes_larger_than_the_strength_guess():
	portfolio = new_portfolio(kelly_multiplier=0.25)

	# A classifier reporting 0.58 is far more confident than the [0.50, 0.65]
	# mapping infers from a small strength, so it must bet more.
	from_strength = portfolio.calculate_kelly_fraction(0.05)
	from_probability = portfolio.calculate_kelly_fraction(0.05, win_probability=0.58)

	assert from_probability > from_strength


@pytest.mark.parametrize("probability", [0.0, 1.0, 1.5, -0.2])
def test_invalid_win_probability_rejected(probability):
	portfolio = new_portfolio()

	with pytest.raises(ValueError):
		portfolio.calculate_kelly_fraction(0.5, win_probability=probability)


def test_signals_without_win_probability_keep_the_old_sizing():
	portfolio = new_portfolio(kelly_multiplier=0.25)

	# Strategies that never set the field must be sized exactly as before.
	assert portfolio.calculate_kelly_fraction(
		1.0, win_probability=None
	) == pytest.approx(0.075)


def test_order_quantity_uses_equity_not_starting_capital():
	portfolio = new_portfolio(100_000.0, kelly_multiplier=0.25)
	# Equity, not initial capital, drives sizing: halve equity and the
	# position halves with it.
	portfolio.equity = 50_000.0

	quantity = portfolio.calculate_order_quantity(price=100.0, strength=1.0)

	# 50_000 * 0.075 / 100 = 37.5
	assert quantity == pytest.approx(37.5)


def test_position_cap_overrides_a_larger_kelly_bet():
	portfolio = new_portfolio(100_000.0, max_position_fraction=0.02, kelly_multiplier=1.0)

	quantity = portfolio.calculate_order_quantity(price=100.0, strength=1.0)

	# Full Kelly wants 0.30 of equity; the 2% cap wins: 100_000 * 0.02 / 100.
	assert quantity == pytest.approx(20.0)


@pytest.mark.parametrize("price", [0.0, -10.0])
def test_sizing_rejects_non_positive_price(price):
	portfolio = new_portfolio()
	with pytest.raises(ValueError):
		portfolio.calculate_order_quantity(price=price, strength=1.0)


# --------------------------------------------------------------------------
# Market events and marking to market
# --------------------------------------------------------------------------

def test_market_event_records_price_and_marks_the_book():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=123.0)))

	assert portfolio.last_prices["TEST"] == 123.0
	assert len(portfolio._equity_history) == 1
	# Flat book: equity is just cash.
	assert portfolio.equity == 10_000.0


@pytest.mark.parametrize("close", [0.0, -5.0])
def test_market_event_rejects_non_positive_close(close):
	portfolio = new_portfolio()
	with pytest.raises(ValueError):
		portfolio.on_market(MarketEvent(TS, "TEST", bar(close=close)))


def test_open_position_is_revalued_at_the_new_price():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	# Cash: 10_000 - 1_000 = 9_000; position worth 10 * 110 = 1_100.
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=110.0)))

	assert portfolio.cash == pytest.approx(9_000.0)
	assert portfolio.equity == pytest.approx(10_100.0)


def test_short_position_loses_when_price_rises():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=100.0))
	# Short sale credits cash: 10_000 + 1_000 = 11_000.
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=110.0)))

	# Position is -10 * 110 = -1_100 -> equity 9_900, a 100 loss.
	assert portfolio.cash == pytest.approx(11_000.0)
	assert portfolio.equity == pytest.approx(9_900.0)


def test_position_without_a_price_is_skipped_not_zeroed():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(ticker="NOPRICE", quantity=10.0, direction=1, price=100.0))

	portfolio.mark_to_market(TS)

	# Cash was debited but the position has no mark, so it contributes 0
	# rather than being valued at some stale or invented price.
	assert portfolio.equity == pytest.approx(9_000.0)
	assert portfolio._equity_history[-1]["positions_value"] == 0.0


def test_mark_to_market_appends_one_snapshot_per_call():
	portfolio = new_portfolio()
	for i in range(3):
		portfolio.mark_to_market(TS + pd.Timedelta(days=i))

	assert len(portfolio._equity_history) == 3
	assert [row["equity"] for row in portfolio._equity_history] == [100_000.0] * 3


# --------------------------------------------------------------------------
# Signals -> orders
# --------------------------------------------------------------------------

def test_signal_without_a_known_price_emits_nothing():
	portfolio = new_portfolio()
	portfolio.on_signal(SignalEvent(TS, "TEST", 1, 1.0))

	# No mark yet, so the portfolio cannot size anything.
	assert portfolio.events.empty()


def test_signal_on_a_flat_book_emits_a_sized_order():
	portfolio = new_portfolio(100_000.0, kelly_multiplier=0.25)
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))

	portfolio.on_signal(SignalEvent(TS, "TEST", 1, 1.0))

	order = portfolio.events.get()
	assert isinstance(order, OrderEvent)
	assert order.ticker == "TEST"
	assert order.direction == 1
	# min(0.075, 0.10) * 100_000 / 100 = 75
	assert order.quantity == pytest.approx(75.0)


def test_zero_strength_signal_is_dropped():
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))

	portfolio.on_signal(SignalEvent(TS, "TEST", 1, 0.0))

	# Sizing rounds to nothing, so no order is worth sending.
	assert portfolio.events.empty()


def test_signal_agreeing_with_an_open_position_is_ignored():
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))

	portfolio.on_signal(SignalEvent(TS, "TEST", 1, 1.0))

	# Already long; the portfolio does not pyramid into the position.
	assert portfolio.events.empty()


def test_opposing_signal_flattens_rather_than_reverses():
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))
	portfolio.on_fill(fill(quantity=40.0, direction=1, price=100.0))

	portfolio.on_signal(SignalEvent(TS, "TEST", -1, 1.0))

	order = portfolio.events.get()
	# Exactly the open size, not a fresh short on top of the exit.
	assert order.quantity == pytest.approx(40.0)
	assert order.direction == -1


def test_opposing_signal_against_a_short_flattens_with_a_buy():
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))
	portfolio.on_fill(fill(quantity=25.0, direction=-1, price=100.0))

	portfolio.on_signal(SignalEvent(TS, "TEST", 1, 1.0))

	order = portfolio.events.get()
	assert order.quantity == pytest.approx(25.0)
	assert order.direction == 1


def test_order_inherits_the_signal_timestamp():
	# The execution handler compares order and market timestamps to enforce
	# next-bar fills, so this has to be the signal's own time.
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "TEST", bar(close=100.0)))

	signal_time = TS + pd.Timedelta(days=3)
	portfolio.on_signal(SignalEvent(signal_time, "TEST", 1, 1.0))

	assert portfolio.events.get().timestamp == signal_time


def test_signals_for_other_tickers_do_not_see_this_position():
	portfolio = new_portfolio()
	portfolio.on_market(MarketEvent(TS, "AAA", bar(close=100.0)))
	portfolio.on_market(MarketEvent(TS, "BBB", bar(close=100.0)))
	portfolio.on_fill(fill(ticker="AAA", quantity=10.0, direction=1, price=100.0))

	portfolio.on_signal(SignalEvent(TS, "BBB", 1, 1.0))

	# BBB is flat, so this opens a new position rather than being read as
	# agreeing with the AAA long.
	order = portfolio.events.get()
	assert order.ticker == "BBB"
	assert order.quantity > 0


# --------------------------------------------------------------------------
# Fills
# --------------------------------------------------------------------------

def test_buy_fill_debits_cash_and_opens_a_position():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0, commission=5.0))

	assert portfolio.cash == pytest.approx(10_000.0 - 1_000.0 - 5.0)
	position = portfolio.positions["TEST"]
	assert position.quantity == pytest.approx(10.0)
	assert position.average_price == pytest.approx(100.0)
	assert position.entry_date == TS


def test_sell_fill_credits_cash_and_opens_a_short():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=100.0, commission=5.0))

	# Proceeds credited, commission still paid.
	assert portfolio.cash == pytest.approx(10_000.0 + 1_000.0 - 5.0)
	assert portfolio.positions["TEST"].quantity == pytest.approx(-10.0)


def test_commission_is_always_a_cost_on_both_sides():
	long_book = new_portfolio(10_000.0)
	long_book.on_fill(fill(quantity=1.0, direction=1, price=100.0, commission=7.0))

	short_book = new_portfolio(10_000.0)
	short_book.on_fill(fill(quantity=1.0, direction=-1, price=100.0, commission=7.0))

	assert long_book.cash == pytest.approx(9_893.0)
	assert short_book.cash == pytest.approx(10_093.0)


def test_adding_to_a_long_averages_the_cost_basis():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(quantity=30.0, direction=1, price=200.0))

	position = portfolio.positions["TEST"]
	assert position.quantity == pytest.approx(40.0)
	# (10*100 + 30*200) / 40 = 175
	assert position.average_price == pytest.approx(175.0)
	# Averaging in is not a realizing event.
	assert portfolio.trade_log().empty


def test_adding_to_a_short_averages_the_cost_basis():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=100.0))
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=120.0))

	position = portfolio.positions["TEST"]
	assert position.quantity == pytest.approx(-20.0)
	assert position.average_price == pytest.approx(110.0)


def test_closing_a_long_at_a_profit_realizes_pnl_and_logs_the_trade():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=110.0, ts=TS + pd.Timedelta(days=1)))

	# Flat again, so the position is gone entirely.
	assert "TEST" not in portfolio.positions

	trades = portfolio.trade_log()
	assert len(trades) == 1
	row = trades.iloc[0]
	assert row["PnL"] == pytest.approx(100.0)      # 10 * (110 - 100)
	assert row["entry_price"] == pytest.approx(100.0)
	assert row["exit_price"] == pytest.approx(110.0)
	assert row["entry_date"] == TS
	assert row["exit_date"] == TS + pd.Timedelta(days=1)


def test_closing_a_short_at_a_profit_realizes_positive_pnl():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=100.0))
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=90.0))

	# Shorts make money when price falls: 10 * (90 - 100) * -1 = +100.
	assert portfolio.trade_log().iloc[0]["PnL"] == pytest.approx(100.0)


def test_closing_a_long_at_a_loss_realizes_negative_pnl():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=90.0))

	assert portfolio.trade_log().iloc[0]["PnL"] == pytest.approx(-100.0)


def test_partial_close_keeps_the_remainder_at_the_original_basis():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(quantity=4.0, direction=-1, price=120.0))

	position = portfolio.positions["TEST"]
	assert position.quantity == pytest.approx(6.0)
	# The surviving shares keep their cost basis; only the sold ones realized.
	assert position.average_price == pytest.approx(100.0)
	assert position.realized_pnl == pytest.approx(80.0)   # 4 * 20
	assert len(portfolio.trade_log()) == 1


def test_oversized_opposing_fill_flips_the_position():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(
		fill(quantity=25.0, direction=-1, price=110.0, ts=TS + pd.Timedelta(days=1))
	)

	position = portfolio.positions["TEST"]
	# 10 long closed at a profit, the remaining 15 opens a fresh short.
	assert position.quantity == pytest.approx(-15.0)
	assert position.average_price == pytest.approx(110.0)
	assert position.entry_date == TS + pd.Timedelta(days=1)
	# Only the closed 10 are realized, not the full 25.
	assert portfolio.trade_log().iloc[0]["PnL"] == pytest.approx(100.0)


def test_flip_resets_realized_pnl_with_the_new_position():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(quantity=25.0, direction=-1, price=110.0))

	# The old lot's realized PnL stays in the trade log; the newly opened
	# short starts clean rather than inheriting it.
	assert portfolio.positions["TEST"].realized_pnl == 0.0
	assert portfolio.trade_log()["PnL"].sum() == pytest.approx(100.0)


def test_round_trip_cash_matches_pnl_minus_commission():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0, commission=1.0))
	portfolio.on_fill(fill(quantity=10.0, direction=-1, price=110.0, commission=1.1))

	# 10_000 - 1_000 - 1 + 1_100 - 1.1 = 10_097.9
	assert portfolio.cash == pytest.approx(10_097.9)
	assert portfolio.trade_log()["PnL"].sum() == pytest.approx(100.0)


def test_positions_in_different_tickers_are_independent():
	portfolio = new_portfolio(100_000.0)
	portfolio.on_fill(fill(ticker="AAA", quantity=10.0, direction=1, price=100.0))
	portfolio.on_fill(fill(ticker="BBB", quantity=5.0, direction=-1, price=50.0))

	assert portfolio.positions["AAA"].quantity == pytest.approx(10.0)
	assert portfolio.positions["BBB"].quantity == pytest.approx(-5.0)


@pytest.mark.parametrize(
	"kwargs",
	[
		{"quantity": 0.0},
		{"quantity": -5.0},
		{"price": 0.0},
		{"price": -10.0},
		{"direction": 0},
		{"direction": 2},
		{"commission": -1.0},
	],
)
def test_malformed_fills_are_rejected(kwargs):
	portfolio = new_portfolio()
	with pytest.raises(ValueError):
		portfolio.on_fill(fill(**kwargs))


def test_a_rejected_fill_leaves_the_book_untouched():
	portfolio = new_portfolio(10_000.0)
	with pytest.raises(ValueError):
		portfolio.on_fill(fill(quantity=-1.0))

	assert portfolio.cash == 10_000.0
	assert portfolio.positions == {}


# --------------------------------------------------------------------------
# Reporting surfaces
# --------------------------------------------------------------------------

def test_equity_curve_is_empty_but_typed_before_any_mark():
	curve = new_portfolio().equity_curve()

	assert curve.empty
	assert curve.name == "equity"
	assert curve.dtype == float


def test_equity_curve_is_indexed_by_timestamp():
	portfolio = new_portfolio(10_000.0)
	for i in range(3):
		portfolio.mark_to_market(TS + pd.Timedelta(days=i))

	curve = portfolio.equity_curve()
	assert isinstance(curve, pd.Series)
	assert len(curve) == 3
	assert curve.index[0] == TS
	assert curve.iloc[-1] == pytest.approx(10_000.0)


def test_trade_log_has_its_columns_even_when_empty():
	trades = new_portfolio().trade_log()

	assert trades.empty
	assert list(trades.columns) == [
		"entry_date",
		"exit_date",
		"entry_price",
		"exit_price",
		"PnL",
	]


def test_repr_summarizes_the_book():
	portfolio = new_portfolio(10_000.0)
	portfolio.on_fill(fill(quantity=10.0, direction=1, price=100.0))

	text = repr(portfolio)
	assert "cash=9000.00" in text
	assert "open_positions=1" in text
