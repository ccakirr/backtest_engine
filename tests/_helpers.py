"""Synthetic data builders shared by the engine tests.

Everything here is deterministic and offline. No test in this suite is allowed
to touch yfinance or the network, so any component that would normally pull
real bars gets its data injected instead.
"""

import numpy as np
import pandas as pd

from backtest_engine.data.loader import DataFeed
from backtest_engine.events.types import EventQueue, MarketEvent


def synth_ohlc(n=50, start="2023-01-02", freq="D", start_price=100.0, seed=0):
	"""Build an n-row OHLCV frame with a plain (non-MultiIndex) column set.

	Prices follow a small deterministic random walk, and the OHLC relations
	(low <= open/close <= high) hold on every bar so components that read
	High/Low ranges get sane input.
	"""
	rng = np.random.default_rng(seed)
	index = pd.date_range(start=start, periods=n, freq=freq)

	steps = rng.normal(loc=0.0, scale=1.0, size=n)
	close = start_price + np.cumsum(steps)

	# Keep prices strictly positive; the portfolio rejects non-positive closes.
	close = np.maximum(close, 1.0)

	open_ = np.concatenate([[start_price], close[:-1]])
	spread = np.abs(rng.normal(loc=0.0, scale=0.5, size=n)) + 0.1

	high = np.maximum(open_, close) + spread
	low = np.minimum(open_, close) - spread
	low = np.maximum(low, 0.5)

	return pd.DataFrame(
		{
			"Open": open_,
			"High": high,
			"Low": low,
			"Close": close,
			"Volume": rng.integers(1_000, 10_000, size=n).astype(float),
		},
		index=index,
	)


def ramp_ohlc(closes, start="2023-01-02", freq="D"):
	"""Build a frame from an explicit close series.

	Open equals the previous close, and the High/Low bracket the bar tightly.
	Used when a test needs to dictate the exact price path rather than a walk.
	"""
	closes = np.asarray(closes, dtype=float)
	index = pd.date_range(start=start, periods=len(closes), freq=freq)

	open_ = np.concatenate([[closes[0]], closes[:-1]])

	return pd.DataFrame(
		{
			"Open": open_,
			"High": np.maximum(open_, closes) + 0.01,
			"Low": np.minimum(open_, closes) - 0.01,
			"Close": closes,
			"Volume": np.full(len(closes), 1_000.0),
		},
		index=index,
	)


def multiindex_ohlc(frame, ticker="TEST"):
	"""Re-label columns as (field, ticker), the shape yfinance returns.

	Several components defensively unwrap this layout; this lets tests feed
	them the real thing instead of assuming the flat case.
	"""
	frame = frame.copy()
	frame.columns = pd.MultiIndex.from_product([frame.columns, [ticker]])
	return frame


def loaded_feed(n=50, data=None, ticker="TEST"):
	"""A DataFeed with data injected directly, bypassing load()/yfinance."""
	feed = DataFeed(ticker, "2023-01-01", "2024-01-01", "1d")
	feed.data = synth_ohlc(n=n) if data is None else data
	feed.cursor = 0
	return feed


def market_event(feed, ticker="TEST"):
	"""Build a MarketEvent from the feed's current bar.

	Mirrors what the engine's own loop does, including flattening a
	MultiIndex row so bar["Close"] stays a scalar.
	"""
	bars = feed.get_latest_bars(1)
	row = bars.iloc[-1]

	if isinstance(bars.columns, pd.MultiIndex):
		row.index = bars.columns.get_level_values(0)

	return MarketEvent(bars.index[-1], ticker, row)


def drain(queue):
	"""Pop every event currently in the queue, in FIFO order."""
	events = []

	while not queue.empty():
		events.append(queue.get())

	return events


def new_queue():
	return EventQueue()
