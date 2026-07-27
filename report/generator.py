import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..performance.metrics import PerformanceAnalyzer


class ReportGenerator:
	def __init__(
		self,
		analyzer: PerformanceAnalyzer,
		trade_log: pd.DataFrame,
	):
		self.analyzer = analyzer
		self.trade_log = trade_log

	def plot(
		self,
		path: str = "report.png",
	) -> None:
		equity = self.analyzer.equity_curve
		returns = self.analyzer.returns

		high_water_mark = equity.cummax()

		drawdown = (
			high_water_mark - equity
		) / high_water_mark

		rolling_mean = (
			returns
			.rolling(window=63)
			.mean()
		)

		rolling_std = (
			returns
			.rolling(window=63)
			.std()
		)

		rolling_sharpe = (
			rolling_mean
			/ rolling_std
			* np.sqrt(252)
		)

		figure, axes = plt.subplots(
			nrows=3,
			ncols=1,
			figsize=(12, 12),
			sharex=True,
		)

		equity.plot(
			ax=axes[0],
			title="Equity Curve",
		)

		axes[0].set_ylabel("Equity")
		axes[0].grid(True)

		drawdown.plot(
			ax=axes[1],
			title="Drawdown",
		)

		axes[1].set_ylabel("Drawdown")
		axes[1].grid(True)

		rolling_sharpe.plot(
			ax=axes[2],
			title="Rolling 63-Day Sharpe Ratio",
		)

		axes[2].axhline(
			y=0.0,
			linewidth=1.0,
		)

		axes[2].set_ylabel("Sharpe")
		axes[2].set_xlabel("Date")
		axes[2].grid(True)

		figure.tight_layout()
		figure.savefig(
			path,
			dpi=150,
			bbox_inches="tight",
		)

		plt.close(figure)

	def __repr__(self) -> str:
		return (
			f"ReportGenerator("
			f"observations={len(self.analyzer.equity_curve)}, "
			f"trades={len(self.trade_log)}"
			f")"
		)