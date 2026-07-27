"""The whole engine, wired together, on synthetic bars.

The unit suites pin each component in isolation; these run the same event
loop example.py uses and assert the properties that only emerge from the
combination: money is conserved, fills land on the bar after their signal,
and no component ever reaches past the cursor.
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
from backtest_engine.execution.handler import ExecutionHandler
from backtest_engine.performance.metrics import PerformanceAnalyzer
from backtest_engine.portfolio.portfolio import Portfolio
from backtest_engine.strategy.base import SMACrossover, Strategy
from ._helpers import loaded_feed, multiindex_ohlc, ramp_ohlc, synth_ohlc


class ScriptedStrategy(Strategy):
	"""Emits signals on pre-chosen bar numbers, so tests control the flow."""

	def __init__(self, feed, queue, script):
		super().__init__(feed, queue)
		self.script = dict(script)
		self.bar_number = 0
		self.seen_timestamps = []

	def on_market(self, event):
		self.bar_number += 1
		self.seen_timestamps.append(event.timestamp)

		direction = self.script.get(self.bar_number)

		if direction is not None:
			self._emit_signal(event.ticker, direction=direction, strength=1.0)


def run_engine(feed, build_strategy, ticker="TEST", capital=100_000.0, commission=0.0):
	"""The engine loop from example.py, with the event trace captured."""
	events = EventQueue()
	strategy = build_strategy(feed, events)
	portfolio = Portfolio(events, initial_capital=capital)
	execution = ExecutionHandler(events, commission=commission)

	trace = []

	while feed.has_more():
		bars = feed.get_latest_bars(1)

		if bars.empty:
			continue

		row = bars.iloc[-1]

		if isinstance(bars.columns, pd.MultiIndex):
			row.index = bars.columns.get_level_values(0)

		events.put(MarketEvent(bars.index[-1], ticker, row))

		while not events.empty():
			event = events.get()
			trace.append(event)

			if isinstance(event, MarketEvent):
				execution.on_market(event)
				portfolio.last_prices[event.ticker] = float(event.bar["Close"])
				portfolio.mark_to_market(event.timestamp)
				strategy.on_market(event)
			elif isinstance(event, SignalEvent):
				portfolio.on_signal(event)
			elif isinstance(event, OrderEvent):
				execution.on_order(event)
			elif isinstance(event, FillEvent):
				portfolio.on_fill(event)

	return {
		"strategy": strategy,
		"portfolio": portfolio,
		"execution": execution,
		"trace": trace,
	}


def of_type(trace, kind):
	return [event for event in trace if isinstance(event, kind)]


# --------------------------------------------------------------------------
# The loop runs at all
# --------------------------------------------------------------------------

def test_a_full_run_consumes_every_bar():
	feed = loaded_feed(60)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {}))

	assert feed.cursor == 60
	assert len(of_type(result["trace"], MarketEvent)) == 60
	# One equity snapshot per bar.
	assert len(result["portfolio"].equity_curve()) == 60


def test_a_run_with_no_signals_leaves_capital_untouched():
	feed = loaded_feed(40)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {}), capital=25_000.0)

	portfolio = result["portfolio"]
	assert portfolio.cash == pytest.approx(25_000.0)
	assert portfolio.positions == {}
	assert portfolio.trade_log().empty
	# A perfectly flat equity curve.
	assert portfolio.equity_curve().nunique() == 1


def test_the_strategy_only_ever_sees_bars_in_order():
	feed = loaded_feed(30)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {}))

	seen = result["strategy"].seen_timestamps
	assert seen == list(feed.data.index)
	assert seen == sorted(seen)


# --------------------------------------------------------------------------
# Signal -> order -> fill, with the next-bar delay intact
# --------------------------------------------------------------------------

def test_a_signal_fills_on_the_following_bar():
	feed = loaded_feed(20)
	data = feed.data
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1}))

	signals = of_type(result["trace"], SignalEvent)
	fills = of_type(result["trace"], FillEvent)

	assert len(signals) == 1
	assert len(fills) == 1
	# Signal on bar 5 (index 4), fill on bar 6 (index 5).
	assert signals[0].timestamp == data.index[4]
	assert fills[0].timestamp == data.index[5]
	# And at that bar's open, which is the only price not yet known at signal time.
	assert fills[0].fill_price == pytest.approx(float(data["Open"].iloc[5]))


def test_every_fill_strictly_postdates_its_signal():
	feed = loaded_feed(60)
	result = run_engine(
		feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 15: -1, 25: 1, 40: -1})
	)

	signals = of_type(result["trace"], SignalEvent)
	fills = of_type(result["trace"], FillEvent)

	assert len(fills) == len(signals)
	for signal, execution in zip(signals, fills):
		assert execution.timestamp > signal.timestamp


def test_a_signal_on_the_last_bar_never_fills():
	# There is no next bar to fill against, so the order dies pending.
	feed = loaded_feed(20)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {20: 1}))

	assert len(of_type(result["trace"], SignalEvent)) == 1
	assert of_type(result["trace"], FillEvent) == []
	assert len(result["execution"]._pending_orders) == 1
	assert result["portfolio"].positions == {}


def test_events_are_processed_in_causal_order():
	feed = loaded_feed(20)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1}))

	kinds = [type(event).__name__ for event in result["trace"]]

	# The signal precedes its order, which precedes its fill.
	signal_at = kinds.index("SignalEvent")
	order_at = kinds.index("OrderEvent")
	fill_at = kinds.index("FillEvent")
	assert signal_at < order_at < fill_at


# --------------------------------------------------------------------------
# Accounting invariants
# --------------------------------------------------------------------------

def test_equity_equals_cash_plus_marked_positions_at_every_step():
	feed = loaded_feed(50)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1, 35: 1}))

	for snapshot in result["portfolio"]._equity_history:
		assert snapshot["equity"] == pytest.approx(
			snapshot["cash"] + snapshot["positions_value"]
		)


def test_a_round_trip_moves_cash_by_exactly_the_realized_pnl():
	feed = loaded_feed(40)
	result = run_engine(
		feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1}), capital=100_000.0
	)

	portfolio = result["portfolio"]
	# Flat at the end, so all PnL is realized and sitting in cash.
	assert portfolio.positions == {}
	realized = portfolio.trade_log()["PnL"].sum()
	assert portfolio.cash - 100_000.0 == pytest.approx(realized)


def test_commission_makes_the_same_round_trip_strictly_worse():
	free = run_engine(
		loaded_feed(40),
		lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1}),
		commission=0.0,
	)
	costly = run_engine(
		loaded_feed(40),
		lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1}),
		commission=0.01,
	)

	assert costly["portfolio"].cash < free["portfolio"].cash


def test_closing_a_position_records_exactly_one_trade():
	feed = loaded_feed(40)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1}))

	trades = result["portfolio"].trade_log()
	assert len(trades) == 1
	assert trades.iloc[0]["exit_date"] > trades.iloc[0]["entry_date"]


def test_repeated_same_direction_signals_do_not_stack_positions():
	feed = loaded_feed(50)
	result = run_engine(
		feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 10: 1, 15: 1, 20: 1})
	)

	# The first signal opens the position; the rest agree with it and are
	# dropped by the portfolio, so only one fill ever happens.
	assert len(of_type(result["trace"], FillEvent)) == 1
	assert len(result["portfolio"].positions) == 1


def test_alternating_signals_produce_a_clean_flat_book():
	feed = loaded_feed(60)
	result = run_engine(
		feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 15: -1, 25: 1, 35: -1})
	)

	portfolio = result["portfolio"]
	# Each opposing signal flattens rather than reversing, so the book ends flat.
	assert portfolio.positions == {}
	assert len(portfolio.trade_log()) == 2


def test_a_short_round_trip_also_balances():
	feed = loaded_feed(40)
	result = run_engine(
		feed, lambda f, q: ScriptedStrategy(f, q, {5: -1, 20: 1}), capital=100_000.0
	)

	portfolio = result["portfolio"]
	assert portfolio.positions == {}
	assert portfolio.cash - 100_000.0 == pytest.approx(
		portfolio.trade_log()["PnL"].sum()
	)


def test_no_order_is_ever_sized_from_an_unknown_price():
	# The portfolio marks before the strategy runs, so by the time any signal
	# arrives a price exists; nothing should be silently dropped.
	feed = loaded_feed(30)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {3: 1}))

	assert len(of_type(result["trace"], OrderEvent)) == 1


# --------------------------------------------------------------------------
# Real strategy end to end
# --------------------------------------------------------------------------

def test_sma_crossover_runs_end_to_end_and_produces_metrics():
	closes = (
		[100.0] * 15
		+ [100.0 + 2.0 * i for i in range(20)]     # rally
		+ [138.0 - 2.5 * i for i in range(20)]     # collapse
	)
	feed = loaded_feed(data=ramp_ohlc(closes))

	result = run_engine(
		feed, lambda f, q: SMACrossover(f, q, fast=5, slow=15), commission=0.0005
	)

	portfolio = result["portfolio"]
	trace = result["trace"]

	assert of_type(trace, SignalEvent)
	assert of_type(trace, FillEvent)

	analyzer = PerformanceAnalyzer(portfolio.equity_curve(), portfolio.trade_log())
	summary = analyzer.summary()

	assert summary["n_trades"] == len(portfolio.trade_log())
	assert 0.0 <= summary["max_dd"] <= 1.0
	assert 0.0 <= summary["win_rate"] <= 1.0


def test_the_engine_handles_yfinance_style_multiindex_columns():
	feed = loaded_feed(data=multiindex_ohlc(synth_ohlc(n=60), ticker="TEST"))

	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 25: -1}))

	# The row-flattening step keeps bar["Close"] scalar all the way through.
	assert len(result["portfolio"].equity_curve()) == 60
	assert len(result["portfolio"].trade_log()) == 1


def test_equity_curve_is_analyzable_after_a_run():
	feed = loaded_feed(data=ramp_ohlc([100.0 + i * 0.5 for i in range(120)]))
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {10: 1, 80: -1}))

	analyzer = PerformanceAnalyzer(
		result["portfolio"].equity_curve(), result["portfolio"].trade_log()
	)
	summary = analyzer.summary()

	assert all(isinstance(value, (int, float)) for value in summary.values())
	# A position held through a steady uptrend should not report a loss.
	assert result["portfolio"].trade_log()["PnL"].iloc[0] > 0


def test_two_runs_over_the_same_data_are_identical():
	# The engine carries no hidden global state; a rerun must reproduce.
	def build(feed, queue):
		return ScriptedStrategy(feed, queue, {5: 1, 20: -1, 30: 1})

	first = run_engine(loaded_feed(50), build)
	second = run_engine(loaded_feed(50), build)

	pd.testing.assert_series_equal(
		first["portfolio"].equity_curve(),
		second["portfolio"].equity_curve(),
	)
	pd.testing.assert_frame_equal(
		first["portfolio"].trade_log(),
		second["portfolio"].trade_log(),
	)


def test_no_pending_order_survives_a_run_that_ends_flat():
	feed = loaded_feed(50)
	result = run_engine(feed, lambda f, q: ScriptedStrategy(f, q, {5: 1, 20: -1}))

	# Every order was matched to a bar and cleared.
	assert result["execution"]._pending_orders == []
