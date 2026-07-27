"""Strategies only ever see the feed's visible window, and only cross once.

The crossover tests build explicit price paths so the exact bar on which a
signal fires is a fact about the rule, not about the random walk. The base
class tests pin the contract every strategy relies on: signals are stamped
with the current bar's timestamp, never a future one.
"""

import pandas as pd
import pytest

from backtest_engine.events.types import EventQueue, MarketEvent, SignalEvent
from backtest_engine.strategy.base import SMACrossover, Strategy
from ._helpers import drain, loaded_feed, market_event, multiindex_ohlc, ramp_ohlc


class RecordingStrategy(Strategy):
	"""Concrete Strategy that just counts the bars it was shown."""

	def __init__(self, feed, queue):
		super().__init__(feed, queue)
		self.seen = []

	def on_market(self, event):
		self.seen.append(event.timestamp)


def run(strategy, feed, ticker="TEST"):
	"""Walk the feed to the end, handing each bar to the strategy."""
	while feed.has_more():
		strategy.on_market(market_event(feed, ticker))

	return drain(strategy.queue)


# --------------------------------------------------------------------------
# Base class
# --------------------------------------------------------------------------

def test_strategy_is_abstract():
	feed = loaded_feed(10)
	with pytest.raises(TypeError):
		Strategy(feed, EventQueue())


def test_subclass_keeps_its_feed_and_queue():
	feed = loaded_feed(10)
	queue = EventQueue()
	strategy = RecordingStrategy(feed, queue)

	assert strategy.feed is feed
	assert strategy.queue is queue


def test_emit_signal_stamps_the_current_bar():
	feed = loaded_feed(10)
	queue = EventQueue()
	strategy = RecordingStrategy(feed, queue)

	for _ in range(4):
		feed.has_more()

	strategy._emit_signal("TEST", direction=1, strength=0.5)

	signal = queue.get()
	assert isinstance(signal, SignalEvent)
	# Bar index 3 is the current one; anything later would be lookahead.
	assert signal.timestamp == feed.data.index[3]
	assert signal.direction == 1
	assert signal.strength == 0.5


def test_emit_signal_defaults_to_full_strength():
	feed = loaded_feed(10)
	queue = EventQueue()
	strategy = RecordingStrategy(feed, queue)
	feed.has_more()

	strategy._emit_signal("TEST", direction=-1)

	assert queue.get().strength == 1.0


# --------------------------------------------------------------------------
# SMACrossover construction
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
	"fast, slow",
	[
		(0, 10),      # fast must be positive
		(-1, 10),
		(5, 0),       # slow must be positive
		(10, 10),     # fast must be strictly smaller
		(20, 10),
	],
)
def test_invalid_windows_rejected(fast, slow):
	feed = loaded_feed(10)
	with pytest.raises(ValueError):
		SMACrossover(feed, EventQueue(), fast=fast, slow=slow)


def test_valid_windows_are_stored():
	strategy = SMACrossover(loaded_feed(10), EventQueue(), fast=3, slow=8)
	assert strategy.fast_window == 3
	assert strategy.slow_window == 8


# --------------------------------------------------------------------------
# SMACrossover behaviour
# --------------------------------------------------------------------------

def test_no_signal_before_the_slow_window_is_full():
	# 5 bars but a 6-bar requirement (slow + 1) means nothing can be judged.
	feed = loaded_feed(data=ramp_ohlc([1.0, 2.0, 3.0, 4.0, 5.0]))
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	assert run(strategy, feed) == []


def test_golden_cross_emits_exactly_one_long():
	# Flat, then a sharp rally: the fast average crosses up through the slow
	# one and must fire once, not on every subsequent rising bar.
	closes = [100.0] * 8 + [101.0, 103.0, 106.0, 110.0, 115.0, 121.0]
	feed = loaded_feed(data=ramp_ohlc(closes))
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed)

	assert len(signals) == 1
	assert signals[0].direction == 1


def test_death_cross_emits_exactly_one_short():
	closes = [100.0] * 8 + [99.0, 97.0, 94.0, 90.0, 85.0, 79.0]
	feed = loaded_feed(data=ramp_ohlc(closes))
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed)

	assert len(signals) == 1
	assert signals[0].direction == -1


def test_a_reversal_produces_both_crosses_in_order():
	closes = (
		[100.0] * 8
		+ [102.0, 105.0, 109.0, 114.0, 120.0]     # rally -> golden cross
		+ [114.0, 107.0, 99.0, 90.0, 80.0, 69.0]  # collapse -> death cross
	)
	feed = loaded_feed(data=ramp_ohlc(closes))
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed)

	assert [s.direction for s in signals] == [1, -1]
	# And they must be strictly ordered in time.
	assert signals[0].timestamp < signals[1].timestamp


def test_a_flat_market_never_crosses():
	feed = loaded_feed(data=ramp_ohlc([100.0] * 30))
	strategy = SMACrossover(feed, EventQueue(), fast=3, slow=10)

	assert run(strategy, feed) == []


def test_a_pure_uptrend_crosses_only_once():
	# Monotone rise: fast is above slow from the first computable bar onward,
	# so after the initial cross there is nothing left to cross.
	closes = [100.0 + i for i in range(30)]
	feed = loaded_feed(data=ramp_ohlc(closes))
	strategy = SMACrossover(feed, EventQueue(), fast=3, slow=10)

	signals = run(strategy, feed)

	assert len(signals) <= 1


def test_signals_carry_the_bar_timestamp_not_a_future_one():
	closes = [100.0] * 8 + [101.0, 103.0, 106.0, 110.0, 115.0, 121.0]
	feed = loaded_feed(data=ramp_ohlc(closes))
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed)

	assert signals
	for signal in signals:
		assert signal.timestamp in set(feed.data.index)


def test_signal_ticker_comes_from_the_event():
	closes = [100.0] * 8 + [101.0, 103.0, 106.0, 110.0, 115.0, 121.0]
	feed = loaded_feed(data=ramp_ohlc(closes), ticker="EURUSD=X")
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed, ticker="EURUSD=X")

	assert all(s.ticker == "EURUSD=X" for s in signals)


def test_multiindex_columns_are_handled():
	# yfinance returns (field, ticker) columns for a single ticker, which
	# would make bars["Close"] a DataFrame; the strategy must unwrap it.
	closes = [100.0] * 8 + [101.0, 103.0, 106.0, 110.0, 115.0, 121.0]
	data = multiindex_ohlc(ramp_ohlc(closes), ticker="TEST")
	feed = loaded_feed(data=data)
	strategy = SMACrossover(feed, EventQueue(), fast=2, slow=5)

	signals = run(strategy, feed)

	assert len(signals) == 1
	assert signals[0].direction == 1


def test_repr_shows_the_windows():
	strategy = SMACrossover(loaded_feed(10), EventQueue(), fast=4, slow=9)
	text = repr(strategy)
	assert "fast=4" in text
	assert "slow=9" in text
