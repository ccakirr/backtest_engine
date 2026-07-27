"""Minimal event loop that runs the engine end to end."""

import pandas as pd

from .data.loader import DataFeed
from .events.types import EventQueue, MarketEvent, SignalEvent, OrderEvent, FillEvent
from .strategy.base import Strategy, SMACrossover
from .portfolio.portfolio import Portfolio
from .execution.handler import ExecutionHandler
from .performance.metrics import PerformanceAnalyzer
from .report.generator import ReportGenerator

TICKER = "GBPUSD=X"
START = "2024-08-01"
END = "2026-07-27"
INTERVAL = "1h"


class Scalper(Strategy):
	"""Mean-reversion scalper for intraday bars.

	Fades short-term overextension: when price stretches far enough below its
	moving average, measured in standard deviations, it buys the dip and
	expects a snap back. A symmetric short is taken when price stretches
	above. Exits emit an opposing signal, which the portfolio reads as a
	flattening instruction.
	"""

	def __init__(self, feed, queue, lookback=20, entry_z=2.0, exit_z=0.5, allow_shorts=True):
		super().__init__(feed, queue)

		if lookback < 2:
			raise ValueError("lookback must be at least 2.")
		if entry_z <= 0:
			raise ValueError("entry_z must be positive.")
		if not 0 <= exit_z < entry_z:
			raise ValueError("exit_z must be in [0, entry_z).")

		self.lookback = lookback
		self.entry_z = entry_z
		self.exit_z = exit_z
		self.allow_shorts = allow_shorts

		self._position_direction = 0

	def on_market(self, event: MarketEvent) -> None:
		"""Score the current bar's stretch from the mean and act on it."""
		bars = self.feed.get_latest_bars(self.lookback)

		if len(bars) < self.lookback:
			return

		close = bars["Close"]
		if isinstance(close, pd.DataFrame):
			close = close.iloc[:, 0]

		std = close.std()

		if std == 0 or pd.isna(std):
			return

		z_score = (close.iloc[-1] - close.mean()) / std

		if self._position_direction != 0:
			reverted = abs(z_score) <= self.exit_z

			# Crude stop: the move kept going against us instead of reverting.
			overshot = (
				self._position_direction == 1 and z_score >= self.entry_z
			) or (
				self._position_direction == -1 and z_score <= -self.entry_z
			)

			if reverted or overshot:
				self._emit_signal(event.ticker, direction=-self._position_direction)
				self._position_direction = 0

			return

		# Strength scales with how stretched the move is, kept in [0, 1]
		# because the portfolio's Kelly sizing assumes that range.
		strength = max(0.0, min(abs(z_score) - self.entry_z, 1.0))

		if z_score <= -self.entry_z:
			self._emit_signal(event.ticker, direction=1, strength=strength)
			self._position_direction = 1
		elif z_score >= self.entry_z and self.allow_shorts:
			self._emit_signal(event.ticker, direction=-1, strength=strength)
			self._position_direction = -1

	def __repr__(self) -> str:
		return (
			f"Scalper("
			f"lookback={self.lookback}, "
			f"entry_z={self.entry_z}, "
			f"exit_z={self.exit_z}"
			f")"
		)


class SwingBreakout(Strategy):
	"""Momentum breakout swing trade held for roughly one to two days.

	Enters when price closes beyond the extreme of the recent range and the
	trend filter agrees, then rides the move. Unlike the scalper this holds
	overnight, so every position carries an explicit ATR-based stop, a profit
	target set as a multiple of that stop, and a hard time limit that flattens
	anything still open once the intended horizon has passed.

	Bar counts are used for the horizon, so ``max_hold_bars`` has to match the
	feed's interval: on hourly bars a two-day swing is roughly 14 bars.
	"""

	def __init__(
		self,
		feed,
		queue,
		lookback=20,
		trend_window=50,
		atr_window=14,
		stop_atr=1.5,
		target_atr=3.0,
		max_hold_bars=14,
		allow_shorts=True,
	):
		super().__init__(feed, queue)

		if lookback < 2:
			raise ValueError("lookback must be at least 2.")
		if trend_window < 2:
			raise ValueError("trend_window must be at least 2.")
		if atr_window < 2:
			raise ValueError("atr_window must be at least 2.")
		if stop_atr <= 0:
			raise ValueError("stop_atr must be positive.")
		if target_atr <= stop_atr:
			raise ValueError("target_atr must exceed stop_atr.")
		if max_hold_bars < 1:
			raise ValueError("max_hold_bars must be at least 1.")

		self.lookback = lookback
		self.trend_window = trend_window
		self.atr_window = atr_window
		self.stop_atr = stop_atr
		self.target_atr = target_atr
		self.max_hold_bars = max_hold_bars
		self.allow_shorts = allow_shorts

		self._position_direction = 0
		self._entry_price = 0.0
		self._stop_price = 0.0
		self._target_price = 0.0
		self._bars_held = 0

		self.exit_reasons = {"stop": 0, "target": 0, "timeout": 0}

	def _column(self, bars, name):
		"""Pull one OHLC column as a Series regardless of column nesting."""
		column = bars[name]

		if isinstance(column, pd.DataFrame):
			column = column.iloc[:, 0]

		return column

	def _average_true_range(self, bars):
		"""Average true range over ``atr_window``, or None if unavailable.

		Falls back to the high-low range when a previous close is missing,
		which is what makes the first bar of the window usable.
		"""
		high = self._column(bars, "High")
		low = self._column(bars, "Low")
		close = self._column(bars, "Close")

		previous_close = close.shift(1)

		true_range = pd.concat(
			[
				high - low,
				(high - previous_close).abs(),
				(low - previous_close).abs(),
			],
			axis=1,
		).max(axis=1)

		atr = true_range.tail(self.atr_window).mean()

		if pd.isna(atr) or atr <= 0:
			return None

		return float(atr)

	def on_market(self, event: MarketEvent) -> None:
		"""Manage an open swing, or look for a fresh breakout."""
		required = max(self.lookback, self.trend_window, self.atr_window) + 1
		bars = self.feed.get_latest_bars(required)

		if len(bars) < required:
			return

		close = self._column(bars, "Close")
		price = float(close.iloc[-1])

		if self._position_direction != 0:
			self._manage_open_position(event, price)
			return

		atr = self._average_true_range(bars)

		if atr is None:
			return

		high = self._column(bars, "High")
		low = self._column(bars, "Low")

		# The current bar is excluded so the breakout level is the range the
		# price is breaking out of, not one that already contains it.
		prior_high = float(high.iloc[-self.lookback - 1:-1].max())
		prior_low = float(low.iloc[-self.lookback - 1:-1].min())

		trend_ma = float(close.iloc[-self.trend_window:].mean())

		if price > prior_high and price > trend_ma:
			self._enter(event, direction=1, price=price, atr=atr)
		elif price < prior_low and price < trend_ma and self.allow_shorts:
			self._enter(event, direction=-1, price=price, atr=atr)

	def _enter(self, event, direction, price, atr):
		"""Open a swing and pin its stop, target and horizon."""
		self._position_direction = direction
		self._entry_price = price
		self._stop_price = price - direction * self.stop_atr * atr
		self._target_price = price + direction * self.target_atr * atr
		self._bars_held = 0

		# Breakouts are treated as equally convincing; the risk is bounded by
		# the stop rather than by position size.
		self._emit_signal(event.ticker, direction=direction, strength=0.6)

	def _manage_open_position(self, event, price):
		"""Close the swing once it hits a stop, target or its time limit."""
		self._bars_held += 1

		direction = self._position_direction

		hit_stop = (
			price <= self._stop_price if direction == 1
			else price >= self._stop_price
		)
		hit_target = (
			price >= self._target_price if direction == 1
			else price <= self._target_price
		)
		timed_out = self._bars_held >= self.max_hold_bars

		if not (hit_stop or hit_target or timed_out):
			return

		# Stop is checked first so a bar that gapped through both is not
		# recorded as a win.
		if hit_stop:
			self.exit_reasons["stop"] += 1
		elif hit_target:
			self.exit_reasons["target"] += 1
		else:
			self.exit_reasons["timeout"] += 1

		self._emit_signal(event.ticker, direction=-direction)
		self._position_direction = 0

	def __repr__(self) -> str:
		return (
			f"SwingBreakout("
			f"lookback={self.lookback}, "
			f"trend={self.trend_window}, "
			f"stop={self.stop_atr}atr, "
			f"target={self.target_atr}atr, "
			f"max_hold={self.max_hold_bars}"
			f")"
		)


def run_backtest(name, build_strategy, commission=0.0002, capital=10000.0):
	"""Run one strategy end to end and return its portfolio and strategy.

	Each run gets a fresh queue, feed and portfolio so the strategies stay
	independent and comparable.
	"""
	events = EventQueue()

	feed = DataFeed(TICKER, START, END, INTERVAL)

	strategy = build_strategy(feed, events)

	portfolio = Portfolio(events, initial_capital=capital)
	execution = ExecutionHandler(events, commission=commission)

	feed.load()

	while feed.has_more():
		bars = feed.get_latest_bars(1)

		if bars.empty:
			continue

		row = bars.iloc[-1]

		# yfinance gives (field, ticker) columns for a single ticker, which
		# would make bar["Open"] a Series instead of a scalar.
		if isinstance(bars.columns, pd.MultiIndex):
			row.index = bars.columns.get_level_values(0)

		events.put(MarketEvent(bars.index[-1], TICKER, row))

		while not events.empty():
			event = events.get()

			if isinstance(event, MarketEvent):
				# Execution first: orders from the previous bar fill at this
				# bar's open, before the strategy can emit anything new.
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

	return strategy, portfolio


def report(name, strategy, portfolio):
	"""Print the metrics for one run and save its chart."""
	equity = portfolio.equity_curve()
	trades = portfolio.trade_log()

	analyzer = PerformanceAnalyzer(equity, trades)
	summary = analyzer.summary()

	print(f"\n=== {name} ===")
	print(strategy)
	print(portfolio)
	print(analyzer)

	# Hourly bars, so annualize over trading hours rather than trading days.
	print(f"sharpe:   {analyzer.sharpe(periods=252 * 7):.2f}")
	print(f"max dd:   {summary['max_dd']:.2%}")
	print(f"cagr:     {analyzer.cagr(periods=252 * 7):.2%}")
	print(f"trades:   {summary['n_trades']}")
	print(f"win rate: {summary['win_rate']:.1%}")

	if len(trades):
		print(f"total PnL: {trades['PnL'].sum():,.2f}")

		if hasattr(strategy, "exit_reasons"):
			print(f"exits: {strategy.exit_reasons}")

	if len(equity) < 2:
		print("(equity curve too short to plot)")
		return

	path = f"report_{name}.png"
	ReportGenerator(analyzer, trades).plot(path)
	print(f"saved {path}")


def main():
	runs = [
		(
			"swing",
			# On hourly bars a one to two day swing is roughly 7 to 14 bars.
			lambda feed, events: SwingBreakout(
				feed,
				events,
				lookback=20,
				trend_window=50,
				stop_atr=1.5,
				target_atr=3.0,
				max_hold_bars=14,
			),
		),
		(
			"scalper",
			lambda feed, events: Scalper(feed, events, lookback=20, entry_z=2.0),
		),
		(
			"sma",
			lambda feed, events: SMACrossover(feed, events, fast=20, slow=50),
		),
	]

	for name, build in runs:
		strategy, portfolio = run_backtest(name, build)
		report(name, strategy, portfolio)


if __name__ == "__main__":
	main()
