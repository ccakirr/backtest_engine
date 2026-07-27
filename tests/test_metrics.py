"""Performance numbers are checked against closed-form values, not the code.

Each metric is fed a curve whose answer can be worked out by hand, so a
regression in the formula fails here rather than silently flattering a
strategy's reported Sharpe.
"""

import numpy as np
import pandas as pd
import pytest

from backtest_engine.performance.metrics import PerformanceAnalyzer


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


# --------------------------------------------------------------------------
# Returns
# --------------------------------------------------------------------------

def test_returns_are_one_shorter_than_the_curve():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 121.0]))

	# pct_change drops the first observation, which has no prior to compare to.
	assert len(analyzer.returns) == 2
	assert analyzer.returns.iloc[0] == pytest.approx(0.10)
	assert analyzer.returns.iloc[1] == pytest.approx(0.10)


def test_single_observation_yields_no_returns():
	assert PerformanceAnalyzer(curve([100.0])).returns.empty


# --------------------------------------------------------------------------
# Sharpe
# --------------------------------------------------------------------------

def test_sharpe_of_a_constant_curve_is_zero():
	# No variance and no drift: undefined in principle, reported as 0.
	assert PerformanceAnalyzer(curve([100.0] * 10)).sharpe() == 0.0


def test_sharpe_is_zero_without_returns():
	assert PerformanceAnalyzer(curve([100.0])).sharpe() == 0.0


def test_sharpe_matches_the_annualized_formula():
	equity = curve([100.0, 110.0, 105.0, 115.0, 120.0])
	analyzer = PerformanceAnalyzer(equity)

	returns = equity.pct_change().dropna()
	expected = returns.mean() / returns.std() * np.sqrt(252)

	assert analyzer.sharpe() == pytest.approx(float(expected))


def test_sharpe_scales_with_the_annualization_period():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 105.0, 115.0, 120.0]))

	daily = analyzer.sharpe(periods=252)
	hourly = analyzer.sharpe(periods=252 * 7)

	# Hourly bars annualize over more periods, so the ratio is sqrt(7).
	assert hourly / daily == pytest.approx(np.sqrt(7.0))


def test_risk_free_rate_lowers_the_sharpe():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 105.0, 115.0, 120.0]))

	assert analyzer.sharpe(rf=0.01) < analyzer.sharpe(rf=0.0)


def test_a_losing_curve_has_a_negative_sharpe():
	analyzer = PerformanceAnalyzer(curve([100.0, 95.0, 92.0, 85.0, 80.0]))
	assert analyzer.sharpe() < 0


# --------------------------------------------------------------------------
# Max drawdown
# --------------------------------------------------------------------------

def test_monotone_growth_has_no_drawdown():
	assert PerformanceAnalyzer(curve([100.0, 110.0, 120.0])).max_drawdown() == 0.0


def test_max_drawdown_is_measured_from_the_high_water_mark():
	# Peak 200, trough 150 -> 25%. The later recovery does not erase it.
	analyzer = PerformanceAnalyzer(curve([100.0, 200.0, 150.0, 180.0]))
	assert analyzer.max_drawdown() == pytest.approx(0.25)


def test_the_deepest_of_several_drawdowns_wins():
	# 10% then 40%: the worst one is reported.
	analyzer = PerformanceAnalyzer(curve([100.0, 90.0, 100.0, 60.0, 100.0]))
	assert analyzer.max_drawdown() == pytest.approx(0.40)


def test_a_total_loss_is_a_full_drawdown():
	# Equity approaching zero from a peak of 100.
	analyzer = PerformanceAnalyzer(curve([100.0, 0.01]))
	assert analyzer.max_drawdown() == pytest.approx(0.9999)


# --------------------------------------------------------------------------
# CAGR
# --------------------------------------------------------------------------

def test_cagr_needs_at_least_two_points():
	assert PerformanceAnalyzer(curve([100.0])).cagr() == 0.0
	assert PerformanceAnalyzer(pd.Series(dtype=float)).cagr() == 0.0


def test_doubling_over_one_year_is_one_hundred_percent():
	# 253 points -> 252 periods -> exactly one year at daily frequency.
	values = np.linspace(100.0, 200.0, 253)
	assert PerformanceAnalyzer(curve(values)).cagr() == pytest.approx(1.0)


def test_doubling_over_two_years_annualizes_to_root_two():
	values = np.linspace(100.0, 200.0, 505)
	assert PerformanceAnalyzer(curve(values)).cagr() == pytest.approx(np.sqrt(2.0) - 1.0)


def test_a_flat_curve_has_zero_cagr():
	assert PerformanceAnalyzer(curve([100.0] * 253)).cagr() == pytest.approx(0.0)


def test_losing_money_gives_a_negative_cagr():
	values = np.linspace(100.0, 50.0, 253)
	assert PerformanceAnalyzer(curve(values)).cagr() == pytest.approx(-0.5)


def test_non_positive_starting_equity_gives_zero():
	assert PerformanceAnalyzer(curve([0.0, 100.0, 200.0])).cagr() == 0.0


def test_cagr_respects_the_period_count():
	values = np.linspace(100.0, 200.0, 253)
	analyzer = PerformanceAnalyzer(curve(values))

	# Treating those 252 periods as hourly makes the same gain span a much
	# shorter horizon, so the annualized rate is far higher.
	assert analyzer.cagr(periods=252 * 7) > analyzer.cagr(periods=252)


# --------------------------------------------------------------------------
# Calmar
# --------------------------------------------------------------------------

def test_calmar_is_zero_when_there_is_no_drawdown():
	# Division by zero is avoided by reporting 0 rather than infinity.
	values = np.linspace(100.0, 200.0, 253)
	assert PerformanceAnalyzer(curve(values)).calmar() == 0.0


def test_calmar_is_cagr_over_max_drawdown():
	values = list(np.linspace(100.0, 150.0, 100)) + list(np.linspace(150.0, 200.0, 153))
	values[50] = 75.0     # carve a real drawdown into the curve
	analyzer = PerformanceAnalyzer(curve(values))

	assert analyzer.calmar() == pytest.approx(analyzer.cagr() / analyzer.max_drawdown())


# --------------------------------------------------------------------------
# Summary
# --------------------------------------------------------------------------

def test_summary_exposes_every_metric():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 105.0, 120.0]))

	summary = analyzer.summary()

	assert set(summary) == {
		"sharpe", "max_dd", "cagr", "calmar", "n_trades", "win_rate"
	}


def test_summary_without_a_trade_log_reports_no_trades():
	summary = PerformanceAnalyzer(curve([100.0, 110.0])).summary()

	assert summary["n_trades"] == 0
	assert summary["win_rate"] == 0.0


def test_summary_with_an_empty_trade_log_reports_no_trades():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0]), trades([]))

	assert analyzer.summary()["n_trades"] == 0


def test_win_rate_counts_strictly_positive_pnl():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0]), trades([10.0, -5.0, 20.0, -1.0]))

	summary = analyzer.summary()
	assert summary["n_trades"] == 4
	assert summary["win_rate"] == pytest.approx(0.5)


def test_a_breakeven_trade_is_not_a_win():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0]), trades([0.0, 10.0]))

	assert analyzer.summary()["win_rate"] == pytest.approx(0.5)


def test_all_winners_is_a_hundred_percent():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0]), trades([1.0, 2.0, 3.0]))

	assert analyzer.summary()["win_rate"] == pytest.approx(1.0)


def test_summary_values_are_plain_floats():
	# The values are printed and serialized downstream, so numpy scalars
	# leaking through would be a nuisance.
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 105.0]), trades([1.0, -1.0]))
	summary = analyzer.summary()

	for key in ("sharpe", "max_dd", "cagr", "calmar", "win_rate"):
		assert isinstance(summary[key], float)


def test_repr_reports_observation_and_trade_counts():
	analyzer = PerformanceAnalyzer(curve([100.0, 110.0, 120.0]), trades([1.0, 2.0]))

	text = repr(analyzer)
	assert "observations=3" in text
	assert "trades=2" in text


def test_repr_handles_a_missing_trade_log():
	assert "trades=0" in repr(PerformanceAnalyzer(curve([100.0, 110.0])))
