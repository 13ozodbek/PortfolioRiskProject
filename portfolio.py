import numpy as np

def portfolio_returns(weights, returns):
    return np.dot(weights, returns.mean())

def portfolio_risk(weights, cov_matrix):
    return np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

def portfolio_var(weights, returns, confidence=0.95):
    portfolio_returns = returns @ weights
    mean = portfolio_returns.mean()
    std = portfolio_returns.std()

    z = 1.65

    var = mean -z * std
    return var

def risk_contribution(weights, cov_matrix):
    portfolio_var = np.dot(weights.T, np.dot(cov_matrix, weights))
    portfolio_std = np.sqrt(portfolio_var)

    marginal = np.dot(cov_matrix, weights) / portfolio_std
    contribution = weights * marginal

    return contribution / portfolio_std


# Sharpe ratio function
def sharpe_ratio(weights, returns, risk_free_rate=0.0):
    portfolio_returns_series = returns @ weights
    excess_return = portfolio_returns_series.mean() - risk_free_rate
    std = portfolio_returns_series.std()
    return excess_return / std



from scipy.optimize import minimize

def optimize_portfolio(returns, risk_free_rate=0.0):
    n_assets = returns.shape[1]

    def neg_sharpe(weights):
        weights = np.array(weights)
        weights = weights / np.sum(weights)
        port_returns = np.dot(weights, returns.mean())
        port_std = np.sqrt(np.dot(weights.T, np.dot(returns.cov(), weights)))
        return -(port_returns - risk_free_rate)/port_std

    constraints = ({'type':'eq', 'fun': lambda x: np.sum(x)-1})
    bounds = tuple((0,1) for _ in range(n_assets))
    result = minimize(neg_sharpe, n_assets*[1./n_assets], bounds=bounds, constraints=constraints)
    return result.x