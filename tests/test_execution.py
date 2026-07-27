"""An order may never fill on the bar that created it.

The handler holds orders until a strictly later bar arrives and fills them at
that bar's open. That single rule is what stops the engine from trading on
information it only had at the close, so most of this file is about the
timestamp comparison and what happens to orders that are still waiting.
"""

import pandas as pd
import pytest

from backtest_engine.events.types import (
	EventQueue,
	FillEvent,
	MarketEvent,
	OrderEvent,
)
from backtest_engine.execution.handler import ExecutionHandler

T0 = pd.Timestamp("2023-01-02")
T1 = pd.Timestamp("2023-01-03")
T2 = pd.Timestamp("2023-01-04")


def bar(open_=100.0, close=100.0):
	return pd.Series(
		{"Open": open_, "High": max(open_, close) + 1.0,
		 "Low": min(open_, close) - 1.0, "Close": close, "Volume": 1_000.0}
	)


def market(timestamp, ticker="TEST", open_=100.0):
	return MarketEvent(timestamp, ticker, bar(open_=open_))


def order(timestamp=T0, ticker="TEST", quantity=10.0, direction=1):
	return OrderEvent(timestamp, ticker, quantity, direction)


def new_handler(commission=0.001):
	queue = EventQueue()
	return ExecutionHandler(queue, commission=commission), queue


# --------------------------------------------------------------------------
# Order intake
# --------------------------------------------------------------------------

def test_accepted_order_is_queued_not_filled_immediately():
	handler, queue = new_handler()
	handler.on_order(order())

	assert len(handler._pending_orders) == 1
	assert queue.empty()


@pytest.mark.parametrize("quantity", [0.0, -5.0])
def test_non_positive_quantity_rejected(quantity):
	handler, _ = new_handler()
	with pytest.raises(ValueError):
		handler.on_order(order(quantity=quantity))


@pytest.mark.parametrize("direction", [0, 2, -2])
def test_invalid_direction_rejected(direction):
	handler, _ = new_handler()
	with pytest.raises(ValueError):
		handler.on_order(order(direction=direction))


def test_rejected_order_is_not_retained():
	handler, _ = new_handler()
	with pytest.raises(ValueError):
		handler.on_order(order(quantity=0.0))

	assert handler._pending_orders == []


# --------------------------------------------------------------------------
# The next-bar rule
# --------------------------------------------------------------------------

def test_order_does_not_fill_on_its_own_bar():
	handler, queue = new_handler()
	handler.on_order(order(timestamp=T0))

	handler.on_market(market(T0))

	# Same timestamp: this is the bar the signal was computed on.
	assert queue.empty()
	assert len(handler._pending_orders) == 1


def test_order_does_not_fill_on_an_earlier_bar():
	handler, queue = new_handler()
	handler.on_order(order(timestamp=T1))

	handler.on_market(market(T0))

	assert queue.empty()
	assert len(handler._pending_orders) == 1


def test_order_fills_at_the_next_bar_open():
	handler, queue = new_handler(commission=0.0)
	handler.on_order(order(timestamp=T0, quantity=10.0, direction=1))

	handler.on_market(market(T1, open_=105.0))

	execution = queue.get()
	assert isinstance(execution, FillEvent)
	# Filled at the open of the *next* bar, not the close of the signal bar.
	assert execution.fill_price == pytest.approx(105.0)
	assert execution.timestamp == T1
	assert execution.quantity == pytest.approx(10.0)
	assert execution.direction == 1


def test_filled_order_is_removed_from_the_book():
	handler, queue = new_handler()
	handler.on_order(order(timestamp=T0))

	handler.on_market(market(T1))
	assert handler._pending_orders == []

	# A second bar produces nothing: the order does not fill twice.
	queue.get()
	handler.on_market(market(T2))
	assert queue.empty()


def test_waiting_order_survives_until_its_bar_arrives():
	handler, queue = new_handler(commission=0.0)
	handler.on_order(order(timestamp=T1))

	handler.on_market(market(T0))     # too early, still pending
	assert len(handler._pending_orders) == 1

	handler.on_market(market(T2, open_=99.0))
	assert queue.get().fill_price == pytest.approx(99.0)


# --------------------------------------------------------------------------
# Ticker routing
# --------------------------------------------------------------------------

def test_a_bar_only_fills_orders_for_its_own_ticker():
	handler, queue = new_handler()
	handler.on_order(order(timestamp=T0, ticker="AAA"))
	handler.on_order(order(timestamp=T0, ticker="BBB"))

	handler.on_market(market(T1, ticker="AAA"))

	fills = []
	while not queue.empty():
		fills.append(queue.get())

	assert [f.ticker for f in fills] == ["AAA"]
	# BBB is untouched, waiting for its own bar.
	assert [o.ticker for o in handler._pending_orders] == ["BBB"]


def test_unrelated_ticker_bar_leaves_everything_pending():
	handler, queue = new_handler()
	handler.on_order(order(timestamp=T0, ticker="AAA"))

	handler.on_market(market(T1, ticker="ZZZ"))

	assert queue.empty()
	assert len(handler._pending_orders) == 1


# --------------------------------------------------------------------------
# Commission
# --------------------------------------------------------------------------

def test_commission_is_a_fraction_of_notional():
	handler, queue = new_handler(commission=0.001)
	handler.on_order(order(timestamp=T0, quantity=10.0))

	handler.on_market(market(T1, open_=200.0))

	# 10 * 200 * 0.001 = 2.0
	assert queue.get().commission == pytest.approx(2.0)


def test_sell_orders_are_charged_the_same_commission():
	handler, queue = new_handler(commission=0.002)
	handler.on_order(order(timestamp=T0, quantity=5.0, direction=-1))

	handler.on_market(market(T1, open_=100.0))

	execution = queue.get()
	# Commission is on absolute notional, so direction does not make it negative.
	assert execution.commission == pytest.approx(1.0)
	assert execution.direction == -1


def test_zero_commission_is_free():
	handler, queue = new_handler(commission=0.0)
	handler.on_order(order(timestamp=T0))

	handler.on_market(market(T1))

	assert queue.get().commission == 0.0


# --------------------------------------------------------------------------
# Bar validation and batching
# --------------------------------------------------------------------------

@pytest.mark.parametrize("open_price", [0.0, -1.0])
def test_non_positive_open_is_rejected(open_price):
	handler, _ = new_handler()
	handler.on_order(order(timestamp=T0))

	with pytest.raises(ValueError):
		handler.on_market(market(T1, open_=open_price))


def test_many_orders_fill_on_one_bar_in_submission_order():
	handler, queue = new_handler(commission=0.0)
	for quantity in (1.0, 2.0, 3.0):
		handler.on_order(order(timestamp=T0, quantity=quantity))

	handler.on_market(market(T1, open_=50.0))

	fills = []
	while not queue.empty():
		fills.append(queue.get())

	assert [f.quantity for f in fills] == [1.0, 2.0, 3.0]
	assert all(f.fill_price == 50.0 for f in fills)
	assert handler._pending_orders == []


def test_a_bar_with_no_pending_orders_is_a_no_op():
	handler, queue = new_handler()
	handler.on_market(market(T1))

	assert queue.empty()


def test_repr_reports_pending_depth():
	handler, _ = new_handler(commission=0.0005)
	assert "pending_orders=0" in repr(handler)

	handler.on_order(order())
	text = repr(handler)
	assert "pending_orders=1" in text
	assert "commission=0.0005" in text
