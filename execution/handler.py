from ..events.types import EventQueue, OrderEvent, MarketEvent, FillEvent

class ExecutionHandler:
	def __init__(self, queue: EventQueue, commission: float = 0.001):
		self.queue = queue
		self.commission = commission
		self._pending_orders: list[OrderEvent] = []

	def on_order(self, order: OrderEvent) -> None:
		if order.quantity <= 0:
			raise ValueError(
				"Order quantity must be positive."
			)

		if order.direction not in (-1, 1):
			raise ValueError(
				"Order direction must be 1 or -1."
			)

		self._pending_orders.append(order)

	def on_market(self, market: MarketEvent) -> None:
		open_price = float(market.bar["Open"])

		if open_price <= 0:
			raise ValueError(
				"Market open price must be positive."
			)

		remaining_orders: list[OrderEvent] = []

		for order in self._pending_orders:
			if order.ticker != market.ticker:
				remaining_orders.append(order)
				continue

			if market.timestamp <= order.timestamp:
				remaining_orders.append(order)
				continue

			trade_value = (
				abs(order.quantity * open_price)
			)

			commission = (
				trade_value * self.commission
			)

			self.queue.put(
				FillEvent(
					timestamp=market.timestamp,
					ticker=order.ticker,
					quantity=order.quantity,
					direction=order.direction,
					fill_price=open_price,
					commission=commission,
				)
			)

		self._pending_orders = remaining_orders

	def __repr__(self) -> str:
		return (
			f"ExecutionHandler("
			f"commission={self.commission}, "
			f"pending_orders={len(self._pending_orders)}"
			f")"
		)