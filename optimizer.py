"""
Optimization Engine: Portfolio optimization using Gurobi (Advanced features)
Note: Requires Gurobi license (free for academic use)
"""
import numpy as np
from typing import Tuple, Optional

try:
    import gurobipy as gp
    from gurobipy import GRB
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False


def optimize_portfolio_gurobi(expected_returns: np.ndarray,
                              cov_matrix: np.ndarray,
                              target_return: float,
                              min_weight: float = 0.0,
                              max_weight: float = 1.0,
                              cardinality_constraint: Optional[int] = None) -> Tuple[np.ndarray, dict]:
    """
    Find minimum variance portfolio using Gurobi optimizer
    
    Supports advanced features like cardinality constraints (exactly N stocks)
    
    Args:
        expected_returns: Expected annualized returns array
        cov_matrix: Annualized covariance matrix
        target_return: Target annual return
        min_weight: Minimum weight per asset
        max_weight: Maximum weight per asset
        cardinality_constraint: If specified, hold exactly N stocks (requires binary variables)
    
    Returns:
        Tuple of (optimal_weights, result_dict)
    """
    if not GUROBI_AVAILABLE:
        raise ImportError("Gurobi is not installed. Install with: pip install gurobipy")
    
    n_assets = len(expected_returns)
    
    # Create model
    model = gp.Model("PortfolioOptimization")
    model.setParam('OutputFlag', 0)  # Suppress output
    
    # Decision variables: portfolio weights
    w = model.addVars(n_assets, lb=min_weight, ub=max_weight, name="weights")
    
    # If cardinality constraint is specified, add binary variables
    if cardinality_constraint is not None:
        z = model.addVars(n_assets, vtype=GRB.BINARY, name="hold_stock")
        
        # Link binary variables to weights
        # If z[i] = 0, then w[i] must be 0
        # If z[i] = 1, then w[i] >= min_weight
        for i in range(n_assets):
            model.addConstr(w[i] <= max_weight * z[i])
            model.addConstr(w[i] >= min_weight * z[i])
        
        # Exactly N stocks held
        model.addConstr(gp.quicksum(z[i] for i in range(n_assets)) == cardinality_constraint)
    
    # Constraint 1: Fully invested (weights sum to 1)
    model.addConstr(gp.quicksum(w[i] for i in range(n_assets)) == 1, name="fully_invested")
    
    # Constraint 2: Achieve target return
    model.addConstr(
        gp.quicksum(w[i] * expected_returns[i] for i in range(n_assets)) >= target_return,
        name="target_return"
    )
    
    # Objective: Minimize portfolio variance = w^T Σ w
    # Build quadratic expression
    portfolio_variance = gp.QuadExpr()
    for i in range(n_assets):
        for j in range(n_assets):
            portfolio_variance += w[i] * cov_matrix[i, j] * w[j]
    
    model.setObjective(portfolio_variance, GRB.MINIMIZE)
    
    # Optimize
    model.optimize()
    
    # Extract results
    if model.status == GRB.OPTIMAL:
        weights = np.array([w[i].x for i in range(n_assets)])
        portfolio_return = weights @ expected_returns
        portfolio_risk = np.sqrt(weights @ cov_matrix @ weights)
        
        result_dict = {
            'success': True,
            'message': 'Optimal solution found',
            'portfolio_return': portfolio_return,
            'portfolio_risk': portfolio_risk,
            'obj_value': model.ObjVal
        }
    else:
        weights = np.zeros(n_assets)
        result_dict = {
            'success': False,
            'message': f'Optimization failed: {model.status}',
            'portfolio_return': None,
            'portfolio_risk': None,
            'obj_value': None
        }
    
    return weights, result_dict


def generate_efficient_frontier_gurobi(expected_returns: np.ndarray,
                                     cov_matrix: np.ndarray,
                                     n_points: int = 50,
                                     min_weight: float = 0.0,
                                     max_weight: float = 1.0,
                                     cardinality_constraint: Optional[int] = None) -> list:
    """
    Generate efficient frontier using Gurobi
    
    Args:
        expected_returns: Expected annualized returns array
        cov_matrix: Annualized covariance matrix
        n_points: Number of points on the frontier
        min_weight: Minimum weight per asset
        max_weight: Maximum weight per asset
        cardinality_constraint: Optional cardinality constraint
    
    Returns:
        List of dictionaries with 'return', 'risk', and 'weights' for each point
    """
    if not GUROBI_AVAILABLE:
        raise ImportError("Gurobi is not installed. Install with: pip install gurobipy")
    
    min_return = expected_returns.min()
    max_return = expected_returns.max()
    
    target_returns = np.linspace(min_return, max_return, n_points)
    
    frontier_results = []
    
    for target_ret in target_returns:
        weights, result = optimize_portfolio_gurobi(
            expected_returns,
            cov_matrix,
            target_ret,
            min_weight,
            max_weight,
            cardinality_constraint
        )
        
        if result['success']:
            frontier_results.append({
                'return': result['portfolio_return'],
                'risk': result['portfolio_risk'],
                'weights': weights
            })
    
    return frontier_results

