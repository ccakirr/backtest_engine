import pandas as pd
import yfinance as yf

class DataFeed:
	def __init__(self, ticker: str, start: str, end: str, interval: str):
		self.ticker = ticker
		self.start = start
		self.end = end
		self.interval = interval
		self.cursor = 0
		self.data = None

	def load(self) -> None:
		"""
		Downloads historical price data for the ticker using yfinance.

		Args:
			None.

		Returns:
			None.
		"""
		self.data = yf.download(self.ticker, start=self.start, end=self.end, interval=self.interval, auto_adjust=True, progress=False)
		self.data.dropna(inplace=True)
		if self.data.empty:
			raise ValueError(f"No data returned for ticker: {self.ticker}.")
		if len(self.data) < 252:
			raise ValueError(f"Dataset is too small. Required: >=252, your dataset: {len(self.data)}.")
		self.cursor = 0

	def get_latest_bars(self, n: int = 1) -> pd.DataFrame:
		"""
		Returns the last n bars seen so far from the data stream.

		Args:
			n (int): Number of bars to retrieve. Default is 1.

		Returns:
				pd.DataFrame: Price data containing the last n bars.
		"""
		if self.data is None:
			raise RuntimeError("DataFeed is not loaded. Call load() first.")
		if n <= 0:
			raise ValueError("n must be positive.")
		visible_data = self.data.iloc[:self.cursor]
		return visible_data.tail(n)

	def get_all_bars(self) -> pd.DataFrame:
		"""
		Returns all bars from the loaded data.

		Args:
			None.

		Returns:
			pd.DataFrame: Price data containing all the bars.
		"""
		if self.data is None:
			raise RuntimeError("DataFeed is not loaded. Call load() first.")
		return self.data.copy()

	def has_more(self) -> bool:
		"""
		Advances the cursor if more bars are available and returns True. Otherwise, returns False.

		Args:
			None.

		Returns:
			bool.
		"""
		if self.data is None:
			raise RuntimeError("DataFeed is not loaded. Call load() first.")
		if self.cursor < len(self.data):
			self.cursor += 1
			return True
		return False

	def __repr__(self) -> str:
		"""
		Returns a string representation of the object’s current state.

		Args:
			None.

		Returns:
			str: That contains all the information about object's attributes.
		"""
		loaded = self.data is not None
		rows = 0 if self.data is None else len(self.data)

		return (
			f"DataFeed("
			f"ticker='{self.ticker}', "
			f"start='{self.start}', "
			f"end='{self.end}', "
			f"interval{self.interval}"
			f"loaded={loaded}, "
			f"rows={rows}, "
			f"cursor={self.cursor}"
			f")"
		)
