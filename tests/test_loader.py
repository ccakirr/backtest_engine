"""The DataFeed must never hand a strategy a bar it could not have seen yet.

These inject synthetic data directly (feed.data = ...) so nothing touches
yfinance or the network; only the cursor/visibility logic is under test.
"""

import pandas as pd
import pytest

from backtest_engine.data.loader import DataFeed
from ._helpers import synth_ohlc


def loaded_feed(n=50):
	feed = DataFeed("TEST", "2023-01-01", "2024-01-01", "1d")
	feed.data = synth_ohlc(n=n)
	feed.cursor = 0
	return feed


def test_latest_bar_never_leaks_the_future():
	feed = loaded_feed(50)
	# Walk forward a few bars.
	for _ in range(10):
		assert feed.has_more() is True
	# cursor == 10 -> exactly 10 bars visible, newest is index 9.
	visible = feed.get_latest_bars(feed.cursor)
	assert len(visible) == 10
	assert visible.index.max() == feed.data.index[feed.cursor - 1]
	# And crucially, no future timestamp is reachable.
	assert visible.index.max() < feed.data.index[feed.cursor]


def test_visible_count_tracks_cursor_every_step():
	feed = loaded_feed(30)
	step = 0
	while feed.has_more():
		step += 1
		# At every step the number of visible bars equals the cursor,
		# and the last visible bar is the current one.
		assert len(feed.get_latest_bars(len(feed.data))) == step
		assert feed.get_latest_bars(1).index[-1] == feed.data.index[step - 1]
	assert step == 30


def test_cursor_advances_then_stops_at_end():
	feed = loaded_feed(5)
	assert [feed.has_more() for _ in range(5)] == [True] * 5
	assert feed.has_more() is False        # exhausted
	assert feed.cursor == 5                # never overruns the data
	assert feed.has_more() is False        # stays exhausted


def test_get_latest_bars_before_load_raises():
	feed = DataFeed("TEST", "2023-01-01", "2024-01-01", "1d")  # data is None
	with pytest.raises(RuntimeError):
		feed.get_latest_bars(1)


def test_get_latest_bars_requires_positive_n():
	feed = loaded_feed(10)
	feed.has_more()
	with pytest.raises(ValueError):
		feed.get_latest_bars(0)


def test_get_all_bars_is_a_copy():
	feed = loaded_feed(10)
	allbars = feed.get_all_bars()
	allbars.iloc[0, 0] = -999.0
	# Mutating the returned frame must not corrupt the feed's own data.
	assert feed.data.iloc[0, 0] != -999.0


def test_before_first_step_nothing_is_visible():
	feed = loaded_feed(10)
	# cursor == 0: the backtest has not advanced yet, so a strategy asking
	# for bars must get an empty frame rather than the first bar.
	assert feed.get_latest_bars(1).empty
	assert len(feed.get_latest_bars(5)) == 0


def test_asking_for_more_bars_than_exist_returns_what_is_there():
	feed = loaded_feed(10)
	for _ in range(3):
		feed.has_more()
	# tail() truncates rather than raising or padding.
	assert len(feed.get_latest_bars(100)) == 3


def test_get_all_bars_ignores_the_cursor():
	feed = loaded_feed(20)
	for _ in range(4):
		feed.has_more()
	# get_all_bars is the lookahead-unsafe accessor, meant for reporting.
	# It deliberately returns everything, not just what has been walked.
	assert len(feed.get_all_bars()) == 20


def test_get_all_bars_before_load_raises():
	feed = DataFeed("TEST", "2023-01-01", "2024-01-01", "1d")
	with pytest.raises(RuntimeError):
		feed.get_all_bars()


def test_has_more_before_load_raises():
	feed = DataFeed("TEST", "2023-01-01", "2024-01-01", "1d")
	with pytest.raises(RuntimeError):
		feed.has_more()


def test_get_latest_bars_rejects_negative_n():
	feed = loaded_feed(10)
	feed.has_more()
	with pytest.raises(ValueError):
		feed.get_latest_bars(-3)


def test_get_latest_bars_defaults_to_one_bar():
	feed = loaded_feed(10)
	for _ in range(6):
		feed.has_more()
	assert len(feed.get_latest_bars()) == 1


def test_visible_window_is_a_contiguous_suffix():
	feed = loaded_feed(20)
	for _ in range(12):
		feed.has_more()
	window = feed.get_latest_bars(5)
	# The last 5 seen bars are bars 7..11, in order.
	pd.testing.assert_index_equal(window.index, feed.data.index[7:12])


def test_repr_reports_load_state_and_cursor():
	feed = DataFeed("TEST", "2023-01-01", "2024-01-01", "1d")
	assert "loaded=False" in repr(feed)
	assert "rows=0" in repr(feed)

	feed.data = synth_ohlc(n=8)
	feed.has_more()
	text = repr(feed)
	assert "loaded=True" in text
	assert "rows=8" in text
	assert "cursor=1" in text
