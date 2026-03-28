from data import get_prices
from metrics import get_returns, standard_deviation, mad, variance, mean_return, covariance_matrix, cv
from portfolio import risk_contribution, sharpe_ratio, optimize_portfolio, portfolio_returns, portfolio_risk, portfolio_var
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

tickers = ['AAPL','NVDA','GOOG', 'META', 'LLY', 'TSLA']
optimized_weights = optimize_portfolio(get_returns(get_prices(tickers, '2020-01-01')))
print(f"Optimized Weights for Max Sharpe: {dict(zip(tickers, np.round(optimized_weights,4)))}")

def portfolio(tickers, weights):
    prices = get_prices(tickers, '2020-01-01')
    returns = get_returns(prices)
    weights = np.array(weights)
    weights = weights / np.sum(weights)
    cov = covariance_matrix(returns)
    data = {'prices':prices,
            'returns':returns,
            'covmatrix':cov,
            'preturn': portfolio_returns(weights, returns),
            'prisk': portfolio_risk(weights, cov),
            'sd':standard_deviation(returns),
            'mean':mean_return(returns),
            'cv':cv(standard_deviation(returns), mean_return(returns)),
            'var_95':portfolio_var(weights, returns),
            'annual_return': portfolio_returns(weights, returns) * 252,
            'annual_risk': portfolio_risk(weights, cov) * np.sqrt(252),
            'annual_sharpe': sharpe_ratio(weights, returns) * np.sqrt(252)
            }
    rc = risk_contribution(weights, data['covmatrix'])
    stats = {
        'sd': data['sd'].round(4).to_dict(),
        'cv': data['cv'].round(2).to_dict(),
        'cmatrix': data['covmatrix'].round(6).to_dict(),
        'return':float(data['preturn']),
        'risk':float(data['prisk']),
        'var95': float(data['var_95']),
        'risk_contribution':dict(zip(tickers, rc.round(4))),
        'sharpe_ratio': float(sharpe_ratio(weights, returns)),
        'annual_return': float(data['annual_return']),
        'annual_risk': float(data['annual_risk']),
        'annual_sharpe': float(data['annual_sharpe']),
    }
    return stats
result = portfolio(tickers, optimized_weights)
print(*result.items(), sep="\n")
print(f"Value at Risk (95%): {result['var95']*100:.2f}%")
print(f"Sharpe Ratio: {result['sharpe_ratio']:.2f}")
print(f"Annual Return: {result['annual_return']*100:.2f}%")
print(f"Annual Risk (Volatility): {result['annual_risk']*100:.2f}%")
print(f"Annual Sharpe Ratio: {result['annual_sharpe']:.2f}")
print(f"Interpretation: On a bad day, portfolio may lose ~{abs(result['var95']*100):.2f}%")

print("\n--- Risk Contribution (Share of Total Risk) ---")
for k, v in result['risk_contribution'].items():
    print(f"{k}: {float(v)*100:.2f}%")

max_asset = max(result['risk_contribution'], key=result['risk_contribution'].get)
print(f"\nMain Risk Driver: {max_asset}")


prices = get_prices(tickers, '2020-01-01')
returns = get_returns(prices)
corr = returns.corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation Heatmap of Portfolio Assets')
plt.show()
