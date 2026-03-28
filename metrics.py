def get_returns(prices):
    returns = prices.pct_change().dropna()
    return returns

def mean_return(returns):
    return returns.mean()

def standard_deviation(returns):
    return returns.std()

def variance(returns):
    return returns.var()

def mad(returns):
    return (returns - returns.mean()).abs().mean()

def covariance_matrix(returns):
    return returns.cov()

def cv(sd, mean):
    return (sd/mean)