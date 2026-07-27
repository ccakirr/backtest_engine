"""Events are the engine's only currency, and the queue is strictly FIFO.

Order matters: the loop drains the queue until it is empty, so a queue that
reordered events would let a fill be applied before the order that caused it.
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


def test_queue_starts_empty():
	queue = EventQueue()
	assert queue.empty() is True


def test_get_on_empty_queue_raises():
	queue = EventQueue()
	with pytest.raises(RuntimeError):
		queue.get()


def test_queue_is_fifo():
	queue = EventQueue()
	first = SignalEvent(pd.Timestamp("2023-01-02"), "TEST", 1, 1.0)
	second = OrderEvent(pd.Timestamp("2023-01-03"), "TEST", 10, 1)
	third = FillEvent(pd.Timestamp("2023-01-04"), "TEST", 10, 1, 100.0, 0.1)

	for event in (first, second, third):
		queue.put(event)

	# The processing order must match the emission order exactly.
	assert queue.get() is first
	assert queue.get() is second
	assert queue.get() is third
	assert queue.empty() is True


def test_empty_flips_as_events_come_and_go():
	queue = EventQueue()
	queue.put(OrderEvent(pd.Timestamp("2023-01-02"), "TEST", 1, 1))
	assert queue.empty() is False

	queue.get()
	assert queue.empty() is True


def test_queue_drains_completely_then_raises_again():
	queue = EventQueue()
	for i in range(5):
		queue.put(OrderEvent(pd.Timestamp("2023-01-02"), "TEST", i + 1, 1))

	drained = []
	while not queue.empty():
		drained.append(queue.get())

	assert [order.quantity for order in drained] == [1, 2, 3, 4, 5]
	with pytest.raises(RuntimeError):
		queue.get()


def test_events_put_while_draining_are_still_seen():
	# The engine re-enters the queue while handling an event (a signal puts an
	# order, an order puts a fill). Appending mid-drain must be picked up by
	# the same drain loop, not deferred.
	queue = EventQueue()
	queue.put(SignalEvent(pd.Timestamp("2023-01-02"), "TEST", 1, 1.0))

	seen = []
	while not queue.empty():
		event = queue.get()
		seen.append(type(event).__name__)

		if isinstance(event, SignalEvent):
			queue.put(OrderEvent(event.timestamp, "TEST", 10, 1))
		elif isinstance(event, OrderEvent):
			queue.put(FillEvent(event.timestamp, "TEST", 10, 1, 100.0, 0.1))

	assert seen == ["SignalEvent", "OrderEvent", "FillEvent"]


def test_repr_reports_pending_size():
	queue = EventQueue()
	assert "size=0" in repr(queue)

	queue.put(OrderEvent(pd.Timestamp("2023-01-02"), "TEST", 1, 1))
	queue.put(OrderEvent(pd.Timestamp("2023-01-03"), "TEST", 1, 1))
	assert "size=2" in repr(queue)


def test_market_event_carries_the_bar_it_was_built_from():
	bar = pd.Series(
		{"Open": 10.0, "High": 11.0, "Low": 9.0, "Close": 10.5, "Volume": 100.0}
	)
	timestamp = pd.Timestamp("2023-01-02")

	event = MarketEvent(timestamp, "TEST", bar)

	assert event.timestamp == timestamp
	assert event.ticker == "TEST"
	assert float(event.bar["Close"]) == 10.5


def test_event_dataclasses_expose_their_fields():
	timestamp = pd.Timestamp("2023-01-02")

	signal = SignalEvent(timestamp, "TEST", -1, 0.4)
	assert (signal.direction, signal.strength) == (-1, 0.4)

	order = OrderEvent(timestamp, "TEST", 12.5, -1)
	assert (order.quantity, order.direction) == (12.5, -1)

	fill = FillEvent(timestamp, "TEST", 12.5, -1, 99.0, 0.25)
	assert (fill.quantity, fill.direction) == (12.5, -1)
	assert (fill.fill_price, fill.commission) == (99.0, 0.25)


def test_events_compare_by_value():
	# Dataclass equality makes assertions in the other suites meaningful:
	# two structurally identical orders are the same order.
	timestamp = pd.Timestamp("2023-01-02")
	assert OrderEvent(timestamp, "TEST", 5, 1) == OrderEvent(timestamp, "TEST", 5, 1)
	assert OrderEvent(timestamp, "TEST", 5, 1) != OrderEvent(timestamp, "TEST", 5, -1)
