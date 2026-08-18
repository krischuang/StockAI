"""Predefined universes for the daily scanner."""

# NASDAQ-100 (representative large-cap tech + growth subset)
NASDAQ100: list[str] = [
    "AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA", "GOOGL", "GOOG", "AVGO",
    "COST", "NFLX", "ASML", "TMUS", "AMD", "CSCO", "ADBE", "PEP", "TXN",
    "QCOM", "INTU", "AMAT", "ISRG", "BKNG", "SBUX", "HON", "VRTX", "ADP",
    "MU", "LRCX", "PANW", "REGN", "GILD", "MDLZ", "ADI", "SNPS", "KLAC",
    "MELI", "CDNS", "CRWD", "ABNB", "MNST", "MAR", "ORLY", "CEG", "FTNT",
    "WDAY", "PAYX", "PYPL", "NXPI", "ON", "MCHP", "ROST", "IDXX", "PCAR",
    "DDOG", "ZS", "EXC", "CSGP", "FANG", "KHC", "ODFL", "GFS", "FAST",
    "BIIB", "ILMN", "SIRI", "DLTR", "ENPH", "ALGN", "LCID", "RIVN",
]

# S&P 500 large caps (top ~80 by weight)
SP500_LARGECAP: list[str] = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META", "TSLA", "BRK-B",
    "UNH", "JPM", "XOM", "JNJ", "V", "PG", "MA", "AVGO", "HD", "CVX",
    "MRK", "ABBV", "LLY", "COST", "PEP", "KO", "WMT", "BAC", "CSCO",
    "PFE", "TMO", "DIS", "ADBE", "CRM", "ACN", "MCD", "NFLX", "AMGN",
    "NKE", "VZ", "ABT", "RTX", "ORCL", "INTC", "WFC", "CMCSA", "TXN",
    "QCOM", "UPS", "HON", "IBM", "CAT", "GS", "BA", "MMM", "SPGI",
    "BLK", "AXP", "INTU", "LOW", "ISRG", "GE", "LMT", "SCHW", "SYK",
    "BKNG", "MDLZ", "ADP", "CI", "ZTS", "MO", "DUK", "SO", "NEE",
    "EOG", "SLB", "COP", "OXY", "MPC", "VLO", "PSX", "USB", "PNC",
]

# US-listed ETFs (broad market + sectors + factors)
ETFS: list[str] = [
    "SPY", "QQQ", "IWM", "DIA", "VTI",         # broad market
    "TLT", "IEF", "SHY", "BND", "AGG",         # bonds
    "GLD", "SLV", "DBC", "GSG",                 # commodities
    "XLK", "XLF", "XLE", "XLV", "XLY",         # sectors
    "XLI", "XLP", "XLU", "XLB", "XLRE",        # more sectors
    "VNQ", "IYR",                               # real estate
    "EFA", "EEM", "VEA", "VWO",                # international
    "ARKK", "SMH", "SOXX",                      # thematic
]

# Crypto top pairs (via Binance/ccxt)
CRYPTO_TOP: list[str] = [
    "BTC/USDT", "ETH/USDT", "BNB/USDT", "SOL/USDT", "XRP/USDT",
    "ADA/USDT", "AVAX/USDT", "DOGE/USDT", "TRX/USDT", "DOT/USDT",
    "MATIC/USDT", "LTC/USDT", "SHIB/USDT", "LINK/USDT", "UNI/USDT",
    "ATOM/USDT", "XLM/USDT", "NEAR/USDT", "APT/USDT", "ARB/USDT",
]

UNIVERSES: dict[str, list[str]] = {
    "nasdaq100": NASDAQ100,
    "sp500_largecap": SP500_LARGECAP,
    "etfs": ETFS,
    "crypto_top": CRYPTO_TOP,
}


def get_universe(name: str) -> list[str]:
    if name not in UNIVERSES:
        raise ValueError(f"Unknown universe '{name}'. "
                         f"Available: {list(UNIVERSES.keys())}")
    return UNIVERSES[name]
