import pandas as pd
import numpy as np

class PerformanceAnalyzer:
	def __init__(
		self,
		equity_curve: pd.Series,
		trade_log: pd.DataFrame | None = None,
	):
		self.equity_curve = equity_curve
		self.trade_log = trade_log
		self.returns = self.equity_curve.pct_change().dropna()

	def sharpe(self, rf:float = 0.0, periods: int = 252) -> float:
		if self.returns.empty:
			return 0.0

		std_return = self.returns.std()

		if std_return == 0:
			return 0.0

		excess_returns = self.returns - rf

		return float(
			excess_returns.mean()
			/ std_return
			* np.sqrt(periods)
		)

	def max_drawdown(self) -> float:
		high_water_mark = self.equity_curve.cummax()

		drawdown = (
			high_water_mark - self.equity_curve
		) / high_water_mark

		return float(drawdown.max())

	def cagr(
		self,
		periods: int = 252,
	) -> float:
		if len(self.equity_curve) < 2:
			return 0.0

		initial_equity = float(
			self.equity_curve.iloc[0]
		)

		final_equity = float(
			self.equity_curve.iloc[-1]
		)

		if initial_equity <= 0:
			return 0.0

		number_of_periods = (
			len(self.equity_curve) - 1
		)

		number_of_years = (
			number_of_periods / periods
		)

		if number_of_years <= 0:
			return 0.0

		return float(
			(final_equity / initial_equity)
			** (1.0 / number_of_years)
			- 1.0
		)

	def calmar(self) -> float:
		max_dd = self.max_drawdown()

		if max_dd == 0:
			return 0.0

		return float(
			self.cagr() / max_dd
		)

	def summary(self) -> dict:
		n_trades = 0
		win_rate = 0.0

		if (
			self.trade_log is not None
			and not self.trade_log.empty
		):

			n_trades = len(self.trade_log)
			
			win_rate =  float(
				(self.trade_log["PnL"] > 0).mean()
			)

		return {
			"sharpe": self.sharpe(),
			"max_dd": self.max_drawdown(),
			"cagr": self.cagr(),
			"calmar": self.calmar(),
			"n_trades": n_trades,
			"win_rate": win_rate,
		}

	def __repr__(self) -> str:
		return (
			f"PerformanceAnalyzer("
			f"observations={len(self.equity_curve)}, "
			f"trades={0 if self.trade_log is None else len(self.trade_log)}"
			f")"
		)