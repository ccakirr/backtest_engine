from abc import ABC, abstractmethod
from ..data.loader import DataFeed
from ..events.types import EventQueue, MarketEvent, SignalEvent
import pandas as pd

class Strategy(ABC):
	"""
	Abstract base class for trading strategies.

	Args:
		feed (DataFeed): Data feed providing access to price bars.
		queue (EventQueue): Event queue to which signals are pushed.
	"""
	def __init__(self, feed: DataFeed, queue: EventQueue):
		self.feed = feed
		self.queue = queue

	@abstractmethod
	def on_market(self, event: MarketEvent) -> None:
		"""
		Handles a new market event and emits signals if applicable.

		Args:
			event (MarketEvent): The market event to process.

		Returns:
			None.
		"""
		pass

	def _emit_signal(
		self, ticker, direction, strength=1.0, win_probability=None
	) -> None:
		"""
		Builds a SignalEvent from the latest bar and pushes it onto the queue.

		Args:
			ticker (str): Ticker the signal applies to.
			direction (int): Signal direction (1 for long, -1 for short).
			strength (float): Signal strength. Default is 1.0.
			win_probability (float | None): Probability that the trade wins,
				when the strategy actually knows it. Pass it only for a real
				estimate, such as a classifier's calibrated output; the
				portfolio then sizes from it directly rather than inferring a
				probability from strength.

		Returns:
			None.
		"""
		latest_bar = self.feed.get_latest_bars(1)
		timestamp = latest_bar.index[-1]

		signal = SignalEvent(
			timestamp=timestamp,
			ticker=ticker,
			direction=direction,
			strength=strength,
			win_probability=win_probability
		)
		self.queue.put(signal)

class SMACrossover(Strategy):
	"""
	Strategy that emits signals on simple moving average crossovers.

	Args:
		feed (DataFeed): Data feed providing access to price bars.
		queue (EventQueue): Event queue to which signals are pushed.
		fast (int): Window size for the fast moving average.
		slow (int): Window size for the slow moving average.
	"""
	def __init__(self, feed: DataFeed, queue: EventQueue, fast: int, slow: int):
		super().__init__(feed, queue)

		if fast <= 0:
			raise ValueError("fast must be positive.")
		if slow <= 0:
			raise ValueError("slow must be positive.")
		if fast >= slow:
			raise ValueError("fast must be smaller than slow.")

		self.fast_window = fast
		self.slow_window = slow

	def on_market(self, event: MarketEvent):
		"""
		Computes fast/slow SMAs and emits a signal on crossover.

		Args:
			event (MarketEvent): The market event to process.

		Returns:
			None.
		"""
		bars = self.feed.get_latest_bars(self.slow_window + 1)

		if len(bars) < self.slow_window + 1:
			return

		close = bars["Close"]
		if isinstance(close, pd.DataFrame):
			close = close.iloc[:, 0]

		prev_fast_ma = close.iloc[-self.fast_window - 1:-1].mean()
		prev_slow_ma = close.iloc[-self.slow_window - 1:-1].mean()
		curr_fast_ma = close.iloc[-self.fast_window:].mean()
		curr_slow_ma = close.iloc[-self.slow_window:].mean()

		if prev_fast_ma <= prev_slow_ma and curr_fast_ma > curr_slow_ma:
			self._emit_signal(event.ticker, direction=1)
		elif prev_fast_ma >= prev_slow_ma and curr_fast_ma < curr_slow_ma:
			self._emit_signal(event.ticker, direction=-1)

	def __repr__(self) -> str:
		"""
		Returns a string representation of the object's current state.

		Args:
			None.

		Returns:
			str: That contains all the information about object's attributes.
		"""
		return f"SMAcrossover(fast={self.fast_window}, slow={self.slow_window})"
