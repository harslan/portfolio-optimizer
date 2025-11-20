"""
Data Layer: Fetch stock prices and compute statistical metrics
"""
import yfinance as yf
import pandas as pd
import numpy as np
from typing import List, Tuple


def fetch_stock_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical stock prices using yfinance API
    
    Args:
        tickers: List of stock ticker symbols
        start_date: Start date in 'YYYY-MM-DD' format
        end_date: End date in 'YYYY-MM-DD' format
    
    Returns:
        DataFrame with stock prices (columns = tickers, index = dates)
    """
    try:
        data = yf.download(tickers, start=start_date, end=end_date, progress=False)
        
        # Handle multi-level columns if multiple tickers
        if len(tickers) == 1:
            prices = data['Close'].to_frame()
            prices.columns = tickers
        else:
            prices = data['Close']
        
        # Drop any rows with missing data
        prices = prices.dropna()
        
        return prices
    except Exception as e:
        raise ValueError(f"Error fetching data: {str(e)}")


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Compute daily returns from stock prices
    
    Args:
        prices: DataFrame with stock prices
    
    Returns:
        DataFrame with daily returns
    """
    returns = prices.pct_change().dropna()
    return returns


def compute_expected_returns(returns: pd.DataFrame, annualization: int = 252) -> np.ndarray:
    """
    Compute expected annualized returns
    
    Args:
        returns: DataFrame with daily returns
        annualization: Number of trading days per year (default 252)
    
    Returns:
        Array of expected annualized returns
    """
    mean_daily_returns = returns.mean()
    expected_annual_returns = mean_daily_returns * annualization
    return expected_annual_returns.values


def compute_covariance_matrix(returns: pd.DataFrame, annualization: int = 252) -> np.ndarray:
    """
    Compute annualized covariance matrix
    
    Args:
        returns: DataFrame with daily returns
        annualization: Number of trading days per year (default 252)
    
    Returns:
        Annualized covariance matrix
    """
    cov_daily = returns.cov()
    cov_annual = cov_daily * annualization
    return cov_annual.values


def compute_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Compute correlation matrix
    
    Args:
        returns: DataFrame with daily returns
    
    Returns:
        Correlation matrix DataFrame
    """
    return returns.corr()


def get_portfolio_statistics(weights: np.ndarray, expected_returns: np.ndarray, 
                            cov_matrix: np.ndarray) -> dict:
    """
    Compute portfolio statistics given weights
    
    Args:
        weights: Portfolio weights array
        expected_returns: Expected annualized returns
        cov_matrix: Annualized covariance matrix
    
    Returns:
        Dictionary with portfolio return, risk (std dev), and Sharpe ratio
    """
    portfolio_return = weights @ expected_returns
    portfolio_variance = weights @ cov_matrix @ weights
    portfolio_risk = np.sqrt(portfolio_variance)
    
    # Sharpe ratio (assuming risk-free rate = 0 for simplicity)
    sharpe_ratio = portfolio_return / portfolio_risk if portfolio_risk > 0 else 0
    
    return {
        'return': portfolio_return,
        'risk': portfolio_risk,
        'variance': portfolio_variance,
        'sharpe_ratio': sharpe_ratio
    }


def compute_risk_contribution(weights: np.ndarray, cov_matrix: np.ndarray) -> np.ndarray:
    """
    Compute risk contribution of each asset to portfolio risk
    
    Args:
        weights: Portfolio weights array
        cov_matrix: Annualized covariance matrix
    
    Returns:
        Array of risk contributions (sums to portfolio risk)
    """
    portfolio_risk = np.sqrt(weights @ cov_matrix @ weights)
    marginal_contrib = cov_matrix @ weights
    risk_contrib = weights * marginal_contrib / portfolio_risk if portfolio_risk > 0 else np.zeros_like(weights)
    return risk_contrib

