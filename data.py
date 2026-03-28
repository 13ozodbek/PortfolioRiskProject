import yfinance as yf

def get_prices(tickers, start):
    data = yf.download(tickers, start)['Close']
    return data



#print(get_prices(['AAPL', 'MSFT', 'NVDA', 'GOOG', 'AMZN'], '2026-03-18'))
