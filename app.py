"""
Streamlit Portfolio Optimizer App
The Complete Workflow: Data Collection → Analysis → Optimization → Recommendation → Visualization
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

from data import (
    fetch_stock_data,
    compute_returns,
    compute_expected_returns,
    compute_covariance_matrix,
    compute_correlation_matrix,
    get_portfolio_statistics,
    compute_risk_contribution
)
from optimizer_scipy import (
    optimize_portfolio,
    generate_efficient_frontier,
    find_minimum_variance_portfolio
)

# Page configuration
st.set_page_config(
    page_title="Portfolio Optimizer",
    page_icon="📊",
    layout="wide"
)

# Title and description
st.title("📊 Portfolio Optimizer")
st.markdown("""
**Prescriptive Analytics in Action**: From data to optimal investment decisions

This app uses portfolio optimization to find the minimum-risk portfolio for your target return.
""")

# Sidebar for user inputs
st.sidebar.header("⚙️ Portfolio Configuration")

# Stock tickers input
tickers_input = st.sidebar.text_area(
    "Stock Tickers (one per line)",
    value="AAPL\nMSFT\nGOOGL\nAMZN\nTSLA",
    help="Enter stock ticker symbols, one per line"
)

# Parse tickers
tickers = [t.strip().upper() for t in tickers_input.split('\n') if t.strip()]
tickers = list(set(tickers))  # Remove duplicates

if not tickers:
    st.error("Please enter at least one stock ticker.")
    st.stop()

# Date range
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input(
        "Start Date",
        value=datetime.now() - timedelta(days=365*2),
        max_value=datetime.now()
    )
with col2:
    end_date = st.date_input(
        "End Date",
        value=datetime.now(),
        max_value=datetime.now()
    )

# Target return
target_return = st.sidebar.slider(
    "Target Annual Return (%)",
    min_value=0.0,
    max_value=50.0,
    value=12.0,
    step=0.5
) / 100

# Constraints
st.sidebar.subheader("Constraints")
min_weight = st.sidebar.slider(
    "Minimum Weight per Asset (%)",
    min_value=0.0,
    max_value=50.0,
    value=0.0,
    step=1.0
) / 100

max_weight = st.sidebar.slider(
    "Maximum Weight per Asset (%)",
    min_value=0.0,
    max_value=100.0,
    value=100.0,
    step=1.0
) / 100

# Optimize button
optimize_button = st.sidebar.button("🚀 Optimize Portfolio", type="primary")

# Main content area
if optimize_button:
    with st.spinner("Fetching data and optimizing portfolio..."):
        try:
            # Step 1: Data Collection
            st.subheader("1️⃣ Data Collection")
            prices = fetch_stock_data(tickers, str(start_date), str(end_date))
            
            if prices.empty:
                st.error("No data retrieved. Please check your ticker symbols and date range.")
                st.stop()
            
            st.success(f"✅ Retrieved {len(prices)} days of data for {len(tickers)} stocks")
            
            # Display price chart
            st.line_chart(prices)
            
            # Step 2: Statistical Analysis
            st.subheader("2️⃣ Statistical Analysis")
            returns = compute_returns(prices)
            expected_returns = compute_expected_returns(returns)
            cov_matrix = compute_covariance_matrix(returns)
            corr_matrix = compute_correlation_matrix(returns)
            
            # Display statistics
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Number of Assets", len(tickers))
            with col2:
                st.metric("Data Points", len(returns))
            with col3:
                st.metric("Average Daily Return", f"{returns.mean().mean()*100:.4f}%")
            
            # Expected returns table
            st.write("**Expected Annual Returns:**")
            returns_df = pd.DataFrame({
                'Ticker': tickers,
                'Expected Return (%)': expected_returns * 100
            }).sort_values('Expected Return (%)', ascending=False)
            st.dataframe(returns_df, use_container_width=True, hide_index=True)
            
            # Correlation matrix heatmap
            st.write("**Correlation Matrix:**")
            fig_corr = px.imshow(
                corr_matrix,
                labels=dict(x="Stock", y="Stock", color="Correlation"),
                x=tickers,
                y=tickers,
                color_continuous_scale="RdBu",
                aspect="auto",
                title="Stock Correlation Heatmap"
            )
            st.plotly_chart(fig_corr, use_container_width=True)
            
            # Step 3 & 4: Optimization
            st.subheader("3️⃣ & 4️⃣ Mathematical Formulation & Optimization")
            
            # Check if target return is feasible
            if target_return > expected_returns.max():
                st.warning(f"⚠️ Target return ({target_return*100:.2f}%) exceeds maximum possible return ({expected_returns.max()*100:.2f}%). Using maximum return.")
                target_return = expected_returns.max()
            elif target_return < expected_returns.min():
                st.warning(f"⚠️ Target return ({target_return*100:.2f}%) is below minimum possible return ({expected_returns.min()*100:.2f}%). Using minimum return.")
                target_return = expected_returns.min()
            
            # Optimize portfolio
            weights, result = optimize_portfolio(
                expected_returns,
                cov_matrix,
                target_return,
                min_weight,
                max_weight
            )
            
            if not result['success']:
                st.error(f"❌ Optimization failed: {result['message']}")
                st.stop()
            
            # Step 5: Recommendation
            st.subheader("5️⃣ Recommendation: Optimal Portfolio Weights")
            
            # Portfolio statistics
            portfolio_stats = get_portfolio_statistics(weights, expected_returns, cov_matrix)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Portfolio Return", f"{portfolio_stats['return']*100:.2f}%")
            with col2:
                st.metric("Portfolio Risk (Std Dev)", f"{portfolio_stats['risk']*100:.2f}%")
            with col3:
                st.metric("Sharpe Ratio", f"{portfolio_stats['sharpe_ratio']:.3f}")
            with col4:
                st.metric("Variance", f"{portfolio_stats['variance']:.6f}")
            
            # Portfolio weights
            weights_df = pd.DataFrame({
                'Ticker': tickers,
                'Weight (%)': weights * 100
            }).sort_values('Weight (%)', ascending=False)
            
            # Filter out zero weights for display
            weights_display = weights_df[weights_df['Weight (%)'] > 0.01]
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.write("**Portfolio Allocation:**")
                st.dataframe(weights_display, use_container_width=True, hide_index=True)
            
            with col2:
                # Pie chart
                fig_pie = px.pie(
                    weights_display,
                    values='Weight (%)',
                    names='Ticker',
                    title="Portfolio Weights"
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Risk contribution
            st.subheader("6️⃣ Visualization & Communication")
            
            risk_contrib = compute_risk_contribution(weights, cov_matrix)
            risk_contrib_df = pd.DataFrame({
                'Ticker': tickers,
                'Risk Contribution (%)': (risk_contrib / portfolio_stats['risk']) * 100
            }).sort_values('Risk Contribution (%)', ascending=False)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Risk Contribution by Stock:**")
                fig_risk = px.bar(
                    risk_contrib_df[risk_contrib_df['Risk Contribution (%)'] > 0.1],
                    x='Ticker',
                    y='Risk Contribution (%)',
                    title="Risk Contribution to Portfolio"
                )
                st.plotly_chart(fig_risk, use_container_width=True)
            
            with col2:
                st.write("**Risk Contribution Table:**")
                st.dataframe(risk_contrib_df, use_container_width=True, hide_index=True)
            
            # Efficient Frontier
            st.write("**Efficient Frontier:**")
            st.markdown("""
            The efficient frontier shows all optimal risk-return combinations.
            Each point represents a portfolio with minimum risk for that return level.
            """)
            
            frontier = generate_efficient_frontier(
                expected_returns,
                cov_matrix,
                n_points=50,
                min_weight=min_weight,
                max_weight=max_weight
            )
            
            if frontier:
                frontier_df = pd.DataFrame(frontier)
                
                # Create efficient frontier plot
                fig_frontier = go.Figure()
                
                # Plot efficient frontier
                fig_frontier.add_trace(go.Scatter(
                    x=frontier_df['risk'] * 100,
                    y=frontier_df['return'] * 100,
                    mode='lines',
                    name='Efficient Frontier',
                    line=dict(color='blue', width=2)
                ))
                
                # Plot individual stocks
                individual_risks = np.sqrt(np.diag(cov_matrix)) * 100
                fig_frontier.add_trace(go.Scatter(
                    x=individual_risks,
                    y=expected_returns * 100,
                    mode='markers+text',
                    name='Individual Stocks',
                    text=tickers,
                    textposition="top center",
                    marker=dict(size=10, color='red', symbol='diamond')
                ))
                
                # Plot optimal portfolio
                fig_frontier.add_trace(go.Scatter(
                    x=[portfolio_stats['risk'] * 100],
                    y=[portfolio_stats['return'] * 100],
                    mode='markers',
                    name='Optimal Portfolio',
                    marker=dict(size=15, color='green', symbol='star')
                ))
                
                fig_frontier.update_layout(
                    title="Efficient Frontier",
                    xaxis_title="Risk (Standard Deviation %)",
                    yaxis_title="Return (%)",
                    hovermode='closest',
                    height=600
                )
                
                st.plotly_chart(fig_frontier, use_container_width=True)
                
                # Show minimum variance portfolio
                min_var_weights, min_var_result = find_minimum_variance_portfolio(
                    expected_returns,
                    cov_matrix,
                    min_weight,
                    max_weight
                )
                
                if min_var_result['success']:
                    st.info(f"💡 **Global Minimum Variance Portfolio**: Return = {min_var_result['portfolio_return']*100:.2f}%, Risk = {min_var_result['portfolio_risk']*100:.2f}%")
            
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            st.exception(e)

else:
    # Welcome message
    st.info("👈 Configure your portfolio in the sidebar and click 'Optimize Portfolio' to get started!")
    
    st.markdown("""
    ### How It Works:
    
    1. **Data Collection**: Fetches historical stock prices using yfinance API
    2. **Statistical Analysis**: Computes returns, covariance matrix, and correlations
    3. **Mathematical Formulation**: Defines the optimization problem (minimize variance subject to constraints)
    4. **Optimization Engine**: Solves using scipy.optimize to find optimal weights
    5. **Recommendation**: Outputs optimal portfolio weights
    6. **Visualization**: Interactive charts showing allocation, efficient frontier, and risk contribution
    
    ### The Optimization Problem:
    
    **Minimize**: Portfolio Variance = w^T Σ w
    
    **Subject to**:
    - w^T μ ≥ r_target (achieve target return)
    - Σ w_i = 1 (fully invested)
    - w_i ≥ 0 (no short selling)
    
    Where:
    - **w** = portfolio weights (decision variables)
    - **Σ** = covariance matrix (from data)
    - **μ** = expected returns (from data)
    - **r_target** = your target return
    """)

