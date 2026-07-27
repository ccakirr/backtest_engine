"""The report writes a real file, so these tests actually render one.

Matplotlib is forced onto the non-interactive Agg backend and every chart is
written into pytest's tmp_path, so nothing opens a window or leaves files in
the repo.
"""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from backtest_engine.performance.metrics import PerformanceAnalyzer
from backtest_engine.report.generator import ReportGenerator


def curve(values, start="2023-01-02"):
	index = pd.date_range(start=start, periods=len(values), freq="D")
	return pd.Series(np.asarray(values, dtype=float), index=index, name="equity")


def trades(pnls):
	return pd.DataFrame(
		{
			"entry_date": pd.date_range("2023-01-02", periods=len(pnls), freq="D"),
			"exit_date": pd.date_range("2023-01-03", periods=len(pnls), freq="D"),
			"entry_price": [100.0] * len(pnls),
			"exit_price": [100.0 + p for p in pnls],
			"PnL": list(pnls),
		}
	)


def wandering_curve(n=300, seed=1):
	rng = np.random.default_rng(seed)
	values = 100_000.0 * np.cumprod(1.0 + rng.normal(0.0003, 0.01, size=n))
	return curve(values)


def generator(equity=None, trade_log=None):
	equity = wandering_curve() if equity is None else equity
	trade_log = trades([5.0, -3.0, 8.0]) if trade_log is None else trade_log

	return ReportGenerator(PerformanceAnalyzer(equity, trade_log), trade_log)


def test_plot_writes_the_file(tmp_path):
	path = tmp_path / "report.png"

	generator().plot(str(path))

	assert path.exists()
	assert path.stat().st_size > 0


def test_plot_writes_a_real_png(tmp_path):
	path = tmp_path / "report.png"
	generator().plot(str(path))

	with open(path, "rb") as handle:
		assert handle.read(8) == b"\x89PNG\r\n\x1a\n"


def test_plot_closes_its_figure(tmp_path):
	# A leaked figure per report would exhaust memory over a parameter sweep.
	plt.close("all")
	before = len(plt.get_fignums())

	generator().plot(str(tmp_path / "report.png"))

	assert len(plt.get_fignums()) == before


def test_plot_overwrites_an_existing_file(tmp_path):
	path = tmp_path / "report.png"
	path.write_bytes(b"stale")

	generator().plot(str(path))

	assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_plot_handles_a_curve_shorter_than_the_rolling_window(tmp_path):
	# The rolling 63-day Sharpe is all-NaN here; the chart must still render.
	path = tmp_path / "short.png"

	generator(equity=curve([100.0, 101.0, 99.0, 102.0])).plot(str(path))

	assert path.exists()


def test_plot_handles_a_flat_curve(tmp_path):
	# Zero variance means the rolling Sharpe divides by zero; matplotlib
	# gets NaN/inf and must still produce a file.
	path = tmp_path / "flat.png"

	generator(equity=curve([100.0] * 100)).plot(str(path))

	assert path.exists()


def test_plot_handles_an_empty_trade_log(tmp_path):
	path = tmp_path / "notrades.png"

	generator(trade_log=trades([])).plot(str(path))

	assert path.exists()


def test_plot_does_not_mutate_the_equity_curve(tmp_path):
	equity = wandering_curve()
	original = equity.copy()

	generator(equity=equity).plot(str(tmp_path / "report.png"))

	pd.testing.assert_series_equal(equity, original)


def test_plot_defaults_to_report_png(tmp_path, monkeypatch):
	monkeypatch.chdir(tmp_path)

	generator().plot()

	assert (tmp_path / "report.png").exists()


def test_repr_reports_observation_and_trade_counts():
	equity = curve([100.0, 110.0, 120.0, 130.0])
	trade_log = trades([1.0, 2.0])
	report = ReportGenerator(PerformanceAnalyzer(equity, trade_log), trade_log)

	text = repr(report)
	assert "observations=4" in text
	assert "trades=2" in text
