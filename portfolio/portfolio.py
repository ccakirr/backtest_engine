from ..events.types import SignalEvent, OrderEvent, FillEvent, EventQueue, MarketEvent
from dataclasses import dataclass
import pandas as pd

@dataclass
class Position:
	"""Current state of an open position in a single ticker.

	Attributes:
		ticker: Symbol the position is held in.
		quantity: Signed size; positive is long, negative is short.
		average_price: Average cost basis of the open quantity.
		entry_date: Timestamp at which the position was opened.
		realized_pnl: Profit and loss realized on this position so far.
	"""

	ticker: str
	quantity: float
	average_price: float
	entry_date: object
	realized_pnl: float = 0.0

	@property
	def direction(self) -> int:
		"""Sign of the position: 1 if long, -1 if short, 0 if flat."""
		if self.quantity > 0:
			return 1

		if self.quantity < 0:
			return -1

		return 0

class Portfolio:
	"""Tracks cash, positions and equity, and turns signals into orders.

	The portfolio consumes market, signal and fill events. Market events
	refresh the last known prices and mark the book to market, signal events
	are sized with a fractional Kelly rule and emitted as orders, and fill
	events update cash, positions and realized PnL.
	"""

	def __init__(
		self,
		events: EventQueue,
		initial_capital: float = 100_100.0,
		max_position_fraction: float = 0.10,
		kelly_multiplier: float = 0.25,
	):
		"""Initialize an empty portfolio funded with the initial capital.

		Args:
			events: Queue the portfolio publishes its order events to.
			initial_capital: Starting cash, must be positive.
			max_position_fraction: Upper bound on the fraction of equity
				allocated to a single new position, in (0, 1].
			kelly_multiplier: Fraction of the full Kelly bet actually taken,
				in (0, 1].

		Raises:
			ValueError: If any argument falls outside its allowed range.
		"""
		if initial_capital <= 0:
			raise ValueError(
				"Initial capital must be positive."
			)

		if not 0 < max_position_fraction <= 1:
			raise ValueError(
				"max_position_fraction must be between 0 and 1."
			)

		if not 0 < kelly_multiplier <= 1:
			raise ValueError(
				"kelly_multiplier must be between 0 and 1."
			)

		self._initial_capital = initial_capital
		self.events = events

		self.cash = initial_capital
		self.equity = initial_capital

		self.max_position_fraction = max_position_fraction
		self.kelly_multiplier = kelly_multiplier

		self.last_prices: dict[str, float] = {}
		self.positions: dict[str, Position] = {}

		self._trade_history: list[dict] = []
		self._equity_history: list[dict] = []

	def mark_to_market(self, timestamp) -> None:
		"""Revalue open positions and append a point to the equity history.

		Positions without a known last price are skipped, so equity keeps
		their stale contribution out rather than valuing them at zero.

		Args:
			timestamp: Time the snapshot is recorded under.
		"""
		positions_value = 0.0

		for ticker, position in self.positions.items():
			price = self.last_prices.get(ticker)

			if price is None:
				continue

			positions_value += position.quantity * price

		self.equity = self.cash + positions_value

		self._equity_history.append({
			"timestamp": timestamp,
			"cash": self.cash,
			"positions_value": positions_value,
			"equity": self.equity,
		})

	def on_market(
		self,
		event: MarketEvent,
	) -> None:
		"""Record a new close price and mark the book to market.

		Args:
			event: Market event carrying the ticker, OHLCV bar and time.

		Raises:
			ValueError: If the close price is not positive.
		"""
		close_price = float(event.bar["Close"])

		if close_price <= 0:
			raise ValueError(
				"Market close price must be positive."
			)

		self.last_prices[event.ticker] = close_price

		self.mark_to_market(event.timestamp)

	def on_signal(
		self,
		signal: SignalEvent,
	) -> None:
		"""Translate a signal into an order event, if one is warranted.

		Nothing is emitted when the ticker has no known price yet, when the
		signal agrees with the direction already held, or when the sized
		quantity rounds down to zero. An opposing signal against an open
		position emits a flattening order for the full position size rather
		than a reversal.

		Args:
			signal: Signal carrying the ticker, direction and strength.
		"""
		ticker = signal.ticker
		price = self.last_prices.get(ticker)

		if price is None:
			return None

		current_position = self.positions.get(ticker)

		if (
			current_position is not None
			and current_position.direction != 0
		):
			if current_position.direction == signal.direction:
				return None

			self.events.put(
				OrderEvent(
					timestamp=signal.timestamp,
					ticker=ticker,
					quantity=abs(current_position.quantity),
					direction=signal.direction,
				)
			)
			return None

		quantity = self.calculate_order_quantity(
			price=price,
			strength=signal.strength,
			win_probability=getattr(signal, "win_probability", None),
		)

		if quantity <= 0:
			return None

		self.events.put(
			OrderEvent(
				timestamp=signal.timestamp,
				ticker=ticker,
				quantity=quantity,
				direction=signal.direction,
			)
		)

	@staticmethod
	def strength_to_win_probability(
		strength: float,
	) -> float:
		"""Map a signal strength to an assumed win probability.

		Strength is clamped to [0, 1] and mapped linearly onto [0.50, 0.65],
		so a zero-strength signal is treated as a coin flip.

		Args:
			strength: Signal strength, nominally in [0, 1].

		Returns:
			The assumed probability of the trade winning.
		"""
		normalized_strength = max(
			0.0,
			min(strength, 1.0),
		)

		return 0.50 + normalized_strength * 0.15

	def calculate_kelly_fraction(
		self,
		strength: float,
		win_probability: float | None = None,
	) -> float:
		"""Compute the fractional Kelly allocation for a signal.

		Assumes an even-money payoff, so full Kelly reduces to
		``2 * p - 1``, which is then scaled by ``kelly_multiplier`` and
		floored at zero.

		Args:
			strength: Signal strength, nominally in [0, 1]. Used only when no
				win probability is supplied.
			win_probability: The trade's actual win probability, when the
				strategy knows it. Passing it skips the inference from
				``strength``, which is a guess across an arbitrary scale and
				systematically understates a confident signal.

		Returns:
			Fraction of equity to allocate, never negative.

		Raises:
			ValueError: If ``win_probability`` is given but not in (0, 1).
		"""
		if win_probability is None:
			win_probability = (
				self.strength_to_win_probability(strength)
			)
		elif not 0.0 < win_probability < 1.0:
			raise ValueError(
				"win_probability must be between 0 and 1."
			)

		full_kelly = (
			2.0 * win_probability
		) - 1.0

		fractional_kelly = (
			full_kelly * self.kelly_multiplier
		)

		return max(fractional_kelly, 0.0)

	def calculate_order_quantity(
		self,
		price: float,
		strength: float,
		win_probability: float | None = None,
	) -> float:
		"""Size a new position from current equity and signal strength.

		The Kelly fraction is capped by ``max_position_fraction`` before
		being applied to equity. The result is a raw, unrounded quantity;
		no lot or share rounding is applied here.

		Args:
			price: Price used to convert capital into quantity.
			strength: Signal strength, nominally in [0, 1].
			win_probability: The trade's actual win probability, when known.

		Returns:
			Quantity to trade, never negative.

		Raises:
			ValueError: If the price is not positive.
		"""
		if price <= 0:
			raise ValueError(
				"Price must be positive."
			)

		kelly_fraction = self.calculate_kelly_fraction(
			strength=strength,
			win_probability=win_probability,
		)

		allocation_fraction = min(
			kelly_fraction,
			self.max_position_fraction,
		)

		capital_to_use = (
			self.equity * allocation_fraction
		)

		quantity = capital_to_use / price

		return max(quantity, 0.0)

	def on_fill(self, fill: FillEvent) -> None:
		"""Apply an execution to cash, positions and the trade log.

		Cash is debited by the signed transaction value and the commission.
		A fill in the same direction as the existing position averages into
		it; an opposing fill realizes PnL on the closed quantity and records
		a trade. A position closed exactly flat is removed, and a fill large
		enough to flip the sign opens a fresh position at the fill price.

		Args:
			fill: Execution carrying ticker, quantity, direction, fill price,
				commission and timestamp.

		Raises:
			ValueError: If the quantity or fill price is not positive, the
				direction is not 1 or -1, or the commission is negative.
		"""
		if fill.quantity <= 0:
			raise ValueError(
				"Fill quantity must be positive."
			)

		if fill.fill_price <= 0:
			raise ValueError(
				"Fill price must be positive."
			)

		if fill.direction not in (-1, 1):
			raise ValueError(
				"Fill direction must be 1 or -1."
			)

		if fill.commission < 0:
			raise ValueError(
				"Commission cannot be negative."
			)

		signed_quantity = (
			fill.quantity * fill.direction
		)

		transaction_value = (
			signed_quantity * fill.fill_price
		)

		self.cash -= transaction_value
		self.cash -= fill.commission

		position = self.positions.get(fill.ticker)

		if position is None:
			self.positions[fill.ticker] = Position(
				ticker=fill.ticker,
				quantity=signed_quantity,
				average_price=fill.fill_price,
				entry_date=fill.timestamp,
			)

			return

		old_quantity = position.quantity
		old_average_price = position.average_price

		new_quantity = (
			old_quantity + signed_quantity
		)

		if old_quantity * signed_quantity > 0:
			old_position_value = (
				abs(old_quantity)
				* old_average_price
			)

			added_position_value = (
				abs(signed_quantity)
				* fill.fill_price
			)

			total_quantity = (
				abs(old_quantity)
				+ abs(signed_quantity)
			)

			position.average_price = (
				old_position_value
				+ added_position_value
			) / total_quantity

			position.quantity = new_quantity

			return

		closed_quantity = min(
			abs(old_quantity),
			abs(signed_quantity),
		)

		old_direction = (
			1 if old_quantity > 0 else -1
		)

		realized_pnl_change = (
			closed_quantity
			* (fill.fill_price - old_average_price)
			* old_direction
		)

		position.realized_pnl += realized_pnl_change

		self._trade_history.append({
			"entry_date": position.entry_date,
			"exit_date": fill.timestamp,
			"entry_price": old_average_price,
			"exit_price": fill.fill_price,
			"PnL": realized_pnl_change,
		})

		if new_quantity == 0:
			del self.positions[fill.ticker]
			return

		if old_quantity * new_quantity > 0:
			position.quantity = new_quantity

			return

		self.positions[fill.ticker] = Position(
			ticker=fill.ticker,
			quantity=new_quantity,
			average_price=fill.fill_price,
			entry_date=fill.timestamp,
		)

	def equity_curve(self) -> pd.Series:
		"""Return the recorded equity history as a time-indexed series.

		Returns:
			Equity values indexed by timestamp, or an empty float series
			named ``"equity"`` if the book has never been marked.
		"""
		if not self._equity_history:
			return pd.Series(
				dtype=float,
				name="equity"
			)

		history = pd.DataFrame(
			self._equity_history
		)

		history = history.set_index(
			"timestamp"
		)

		return history["equity"]

	def trade_log(self) -> pd.DataFrame:
		"""Return closed-trade records as a DataFrame.

		Returns:
			One row per realizing fill with entry and exit dates, entry and
			exit prices and realized PnL. Empty, but with those columns, if
			no trade has been closed.
		"""
		columns = [
			"entry_date",
			"exit_date",
			"entry_price",
			"exit_price",
			"PnL",
		]

		return pd.DataFrame(
			self._trade_history,
			columns=columns
		)

	def __repr__(self) -> str:
		"""Return a summary of cash, equity and open position count."""
		return (
			f"Portfolio("
			f"cash={self.cash:.2f}, "
			f"equity={self.equity:.2f}, "
			f"open_positions={len(self.positions)}"
			f")"
		)