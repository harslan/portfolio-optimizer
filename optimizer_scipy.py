"""
Optimization Engine: Portfolio optimization using scipy.optimize
"""
import numpy as np
from scipy.optimize import minimize
from typing import Tuple, Optional


def optimize_portfolio(expected_returns: np.ndarray, 
                      cov_matrix: np.ndarray, 
                      target_return: float,
                      min_weight: float = 0.0,
                      max_weight: float = 1.0) -> Tuple[np.ndarray, dict]:
    """
    Find minimum variance portfolio for a given target return
    
    Minimize: Portfolio Variance = w^T Σ w
    Subject to:
        - w^T μ ≥ r_target (achieve target return)
        - Σ w_i = 1 (fully invested)
        - w_i ≥ 0 (no short selling, or min_weight ≤ w_i ≤ max_weight)
    
    Args:
        expected_returns: Expected annualized returns array
        cov_matrix: Annualized covariance matrix
        target_return: Target annual return (e.g., 0.12 for 12%)
        min_weight: Minimum weight per asset (default 0.0)
        max_weight: Maximum weight per asset (default 1.0)
    
    Returns:
        Tuple of (optimal_weights, result_dict)
        result_dict contains: success, message, portfolio_return, portfolio_risk
    """
    n_assets = len(expected_returns)
    
    # Objective function: minimize portfolio variance
    def portfolio_variance(weights):
        return weights @ cov_matrix @ weights
    
    # Constraint 1: weights sum to 1 (fully invested)
    constraint_sum = {
        'type': 'eq',
        'fun': lambda w: np.sum(w) - 1.0
    }
    
    # Constraint 2: achieve target return
    constraint_return = {
        'type': 'ineq',
        'fun': lambda w: w @ expected_returns - target_return
    }
    
    constraints = [constraint_sum, constraint_return]
    
    # Bounds: no short selling (weights between min_weight and max_weight)
    bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    
    # Initial guess: equal weights
    x0 = np.ones(n_assets) / n_assets
    
    # Solve optimization problem
    result = minimize(
        portfolio_variance,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    # Compute portfolio statistics
    if result.success:
        portfolio_return = result.x @ expected_returns
        portfolio_risk = np.sqrt(result.x @ cov_matrix @ result.x)
    else:
        portfolio_return = None
        portfolio_risk = None
    
    result_dict = {
        'success': result.success,
        'message': result.message,
        'portfolio_return': portfolio_return,
        'portfolio_risk': portfolio_risk,
        'fun': result.fun  # minimum variance value
    }
    
    return result.x, result_dict


def generate_efficient_frontier(expected_returns: np.ndarray,
                               cov_matrix: np.ndarray,
                               n_points: int = 50,
                               min_weight: float = 0.0,
                               max_weight: float = 1.0) -> list:
    """
    Generate efficient frontier by solving optimization for multiple target returns
    
    Args:
        expected_returns: Expected annualized returns array
        cov_matrix: Annualized covariance matrix
        n_points: Number of points on the frontier
        min_weight: Minimum weight per asset
        max_weight: Maximum weight per asset
    
    Returns:
        List of dictionaries with 'return', 'risk', and 'weights' for each point
    """
    min_return = expected_returns.min()
    max_return = expected_returns.max()
    
    # Generate target returns
    target_returns = np.linspace(min_return, max_return, n_points)
    
    frontier_results = []
    
    for target_ret in target_returns:
        weights, result = optimize_portfolio(
            expected_returns,
            cov_matrix,
            target_ret,
            min_weight,
            max_weight
        )
        
        if result['success']:
            frontier_results.append({
                'return': result['portfolio_return'],
                'risk': result['portfolio_risk'],
                'weights': weights
            })
    
    return frontier_results


def find_minimum_variance_portfolio(expected_returns: np.ndarray,
                                   cov_matrix: np.ndarray,
                                   min_weight: float = 0.0,
                                   max_weight: float = 1.0) -> Tuple[np.ndarray, dict]:
    """
    Find the global minimum variance portfolio (no return constraint)
    
    Args:
        expected_returns: Expected annualized returns array
        cov_matrix: Annualized covariance matrix
        min_weight: Minimum weight per asset
        max_weight: Maximum weight per asset
    
    Returns:
        Tuple of (optimal_weights, result_dict)
    """
    n_assets = len(expected_returns)
    
    # Objective function: minimize portfolio variance
    def portfolio_variance(weights):
        return weights @ cov_matrix @ weights
    
    # Constraint: weights sum to 1
    constraint_sum = {
        'type': 'eq',
        'fun': lambda w: np.sum(w) - 1.0
    }
    
    constraints = [constraint_sum]
    
    # Bounds
    bounds = tuple((min_weight, max_weight) for _ in range(n_assets))
    
    # Initial guess: equal weights
    x0 = np.ones(n_assets) / n_assets
    
    # Solve
    result = minimize(
        portfolio_variance,
        x0,
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        options={'maxiter': 1000}
    )
    
    # Compute portfolio statistics
    if result.success:
        portfolio_return = result.x @ expected_returns
        portfolio_risk = np.sqrt(result.x @ cov_matrix @ result.x)
    else:
        portfolio_return = None
        portfolio_risk = None
    
    result_dict = {
        'success': result.success,
        'message': result.message,
        'portfolio_return': portfolio_return,
        'portfolio_risk': portfolio_risk,
        'fun': result.fun
    }
    
    return result.x, result_dict

