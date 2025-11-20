# Portfolio Optimizer - Streamlit App

A comprehensive portfolio optimization application built with Streamlit that implements the complete workflow from data collection to prescriptive recommendations.

## Features

1. **Data Collection**: Fetches historical stock prices using yfinance API
2. **Statistical Analysis**: Computes returns, covariance matrix, and correlations
3. **Mathematical Formulation**: Defines optimization problem (minimize variance subject to constraints)
4. **Optimization Engine**: Solves using scipy.optimize (with optional Gurobi support)
5. **Recommendation**: Outputs optimal portfolio weights
6. **Visualization**: Interactive charts including:
   - Portfolio allocation pie chart
   - Efficient frontier
   - Risk contribution analysis
   - Correlation heatmap

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. (Optional) For Gurobi support, install Gurobi and obtain a license:
   - Academic license: https://www.gurobi.com/academia/academic-program-and-licenses/
   - Install: `pip install gurobipy`

## Usage

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser. Configure your portfolio in the sidebar:
- Enter stock tickers (one per line)
- Set date range
- Choose target return
- Adjust constraints (min/max weights)
- Click "Optimize Portfolio"

## Project Structure

```
portfolio_optimization/
├── app.py              # Streamlit interface
├── optimizer.py        # Gurobi version (optional)
├── optimizer_scipy.py  # scipy version (main)
├── data.py            # Data fetching and statistics
├── requirements.txt    # Dependencies
└── README.md          # This file
```

## The Optimization Problem

**Minimize**: Portfolio Variance = w^T Σ w

**Subject to**:
- w^T μ ≥ r_target (achieve target return)
- Σ w_i = 1 (fully invested)
- w_i ≥ 0 (no short selling)

Where:
- **w** = portfolio weights (decision variables)
- **Σ** = covariance matrix (from data)
- **μ** = expected returns (from data)
- **r_target** = target return

## Deployment

For production deployment to Streamlit Cloud:
- Use the scipy version (no license required)
- Ensure all dependencies are in requirements.txt
- Deploy via Streamlit Cloud: https://streamlit.io/cloud

