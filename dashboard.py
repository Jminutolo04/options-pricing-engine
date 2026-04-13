import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
import yfinance as yf

# ── Page config ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Options Pricing Engine",
    page_icon="📈",
    layout="wide"
)

# ── Title ─────────────────────────────────────────────────────────────
st.title("Options Pricing Engine")
st.markdown("Built with Black-Scholes, Binomial Tree, and Monte Carlo simulation")

# ── Sidebar inputs ────────────────────────────────────────────────────
st.sidebar.header("Parameters")

ticker_symbol = st.sidebar.text_input("Stock Ticker", value="AAPL").upper()
option_type   = st.sidebar.selectbox("Option Type", ["call", "put"])
T             = st.sidebar.slider("Time to Expiration (months)", 1, 24, 6) / 12
sigma         = st.sidebar.slider("Volatility (%)", 5, 100, 25) / 100
r             = st.sidebar.slider("Risk-Free Rate (%)", 0, 10, 5) / 100
n_paths       = st.sidebar.selectbox("Monte Carlo Paths", [1000, 5000, 10000, 50000], index=2)
steps         = st.sidebar.slider("Binomial Tree Steps", 10, 200, 100)

# ── Fetch live stock price ────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.markdown("**Live Market Data**")

try:
    ticker = yf.Ticker(ticker_symbol)
    hist   = ticker.history(period="1d")
    if hist.empty:
        st.sidebar.error("Ticker not found. Using default $100.")
        S = 100.0
    else:
        S = hist['Close'].iloc[-1]
        st.sidebar.success(f"{ticker_symbol}: ${S:.2f}")
except:
    st.sidebar.error("Could not fetch data. Using default $100.")
    S = 100.0

K = st.sidebar.number_input("Strike Price ($)", value=float(round(S)), step=1.0)

# ── Model functions ───────────────────────────────────────────────────
def black_scholes(S, K, T, r, sigma, option_type='call'):
    if T <= 0:
        return max(S - K, 0) if option_type == 'call' else max(K - S, 0)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    if option_type == 'call':
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

def black_scholes_greeks(S, K, T, r, sigma):
    if T <= 0:
        return 0, 0, 0, 0, 0
    d1    = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2    = d1 - sigma * np.sqrt(T)
    delta = norm.cdf(d1)
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100
    theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T)) -
             r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    rho   = K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    return delta, gamma, vega, theta, rho

def binomial_tree(S, K, T, r, sigma, steps=100, option_type='call', american=True):
    dt = T / steps
    u  = np.exp(sigma * np.sqrt(dt))
    d  = 1 / u
    q  = (np.exp(r * dt) - d) / (u - d)
    prices = np.zeros((steps + 1, steps + 1))
    for i in range(steps + 1):
        for j in range(i + 1):
            prices[j, i] = S * (u ** (i - j)) * (d ** j)
    values = np.zeros((steps + 1, steps + 1))
    if option_type == 'call':
        values[:, steps] = np.maximum(prices[:, steps] - K, 0)
    else:
        values[:, steps] = np.maximum(K - prices[:, steps], 0)
    for i in range(steps - 1, -1, -1):
        for j in range(i + 1):
            hold = np.exp(-r * dt) * (q * values[j, i+1] +
                                      (1-q) * values[j+1, i+1])
            if american:
                ex = prices[j, i] - K if option_type == 'call' else K - prices[j, i]
                values[j, i] = max(hold, ex)
            else:
                values[j, i] = hold
    return values[0, 0]

def monte_carlo_antithetic(S, K, T, r, sigma, n_paths=10000, option_type='call'):
    dt   = T / 252
    steps = 252
    half = n_paths // 2
    z    = np.random.standard_normal((steps, half))
    z_anti = -z
    def build_paths(shocks):
        paths    = np.zeros((steps + 1, half))
        paths[0] = S
        for t in range(1, steps + 1):
            paths[t] = paths[t-1] * np.exp((r - 0.5 * sigma**2) * dt +
                                            sigma * np.sqrt(dt) * shocks[t-1])
        return paths
    paths_reg  = build_paths(z)
    paths_anti = build_paths(z_anti)
    if option_type == 'call':
        p_reg  = np.maximum(paths_reg[-1]  - K, 0)
        p_anti = np.maximum(paths_anti[-1] - K, 0)
    else:
        p_reg  = np.maximum(K - paths_reg[-1],  0)
        p_anti = np.maximum(K - paths_anti[-1], 0)
    payoffs = (p_reg + p_anti) / 2
    price   = np.exp(-r * T) * np.mean(payoffs)
    error   = np.std(payoffs) / np.sqrt(half)
    return price, error

# ── Calculate prices ──────────────────────────────────────────────────
with st.spinner("Calculating..."):
    bs_price                          = black_scholes(S, K, T, r, sigma, option_type)
    tree_euro                         = binomial_tree(S, K, T, r, sigma, steps, option_type, american=False)
    tree_amer                         = binomial_tree(S, K, T, r, sigma, steps, option_type, american=True)
    mc_price, mc_error                = monte_carlo_antithetic(S, K, T, r, sigma, n_paths, option_type)
    delta, gamma, vega, theta, rho    = black_scholes_greeks(S, K, T, r, sigma)

# ── Model prices ──────────────────────────────────────────────────────
st.header(f"{ticker_symbol} — {option_type.capitalize()} Option Pricing")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Black-Scholes",        f"${bs_price:.2f}")
col2.metric("Binomial (European)",  f"${tree_euro:.2f}")
col3.metric("Binomial (American)",  f"${tree_amer:.2f}")
col4.metric("Monte Carlo",          f"${mc_price:.2f}", f"±${mc_error:.3f}")

# ── Greeks ────────────────────────────────────────────────────────────
st.header("Greeks")
g1, g2, g3, g4, g5 = st.columns(5)
g1.metric("Delta", f"{delta:.4f}")
g2.metric("Gamma", f"{gamma:.4f}")
g3.metric("Vega",  f"{vega:.4f}")
g4.metric("Theta", f"{theta:.4f}")
g5.metric("Rho",   f"{rho:.4f}")

# ── Charts ────────────────────────────────────────────────────────────
st.header("Charts")
chart1, chart2 = st.columns(2)

# Payoff diagram
with chart1:
    st.subheader("Payoff Diagram")
    stock_prices = np.linspace(S * 0.5, S * 1.5, 300)
    if option_type == 'call':
        profit = np.maximum(stock_prices - K, 0) - bs_price
    else:
        profit = np.maximum(K - stock_prices, 0) - bs_price
    fig1, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(stock_prices, profit, color='royalblue', linewidth=2)
    ax1.axhline(0, color='black', linewidth=0.8, linestyle='--')
    ax1.axvline(S, color='gray', linewidth=1, linestyle=':',
                label=f'Current ${S:.0f}')
    ax1.fill_between(stock_prices, profit, 0,
                     where=(profit > 0), alpha=0.15, color='green')
    ax1.fill_between(stock_prices, profit, 0,
                     where=(profit < 0), alpha=0.15, color='red')
    ax1.set_xlabel('Stock Price at Expiration')
    ax1.set_ylabel('Profit / Loss ($)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    st.pyplot(fig1)
    plt.close()

# Monte Carlo paths
with chart2:
    st.subheader("Monte Carlo Simulation")
    paths     = np.zeros((253, 200))
    paths[0]  = S
    dt        = T / 252
    for t in range(1, 253):
        z         = np.random.standard_normal(200)
        paths[t]  = paths[t-1] * np.exp((r - 0.5 * sigma**2) * dt +
                                         sigma * np.sqrt(dt) * z)
    time_axis = np.linspace(0, T * 12, 253)
    fig2, ax2 = plt.subplots(figsize=(7, 4))
    ax2.plot(time_axis, paths, linewidth=0.5, alpha=0.15, color='royalblue')
    ax2.plot(time_axis, np.mean(paths, axis=1),
             color='red', linewidth=2, label='Average path')
    ax2.axhline(K, color='black', linewidth=1,
                linestyle='--', label=f'Strike ${K:.0f}')
    ax2.set_xlabel('Time (months)')
    ax2.set_ylabel('Stock Price ($)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    st.pyplot(fig2)
    plt.close()

# Model comparison
st.subheader("Model Comparison Across Strikes")
with st.spinner("Building comparison chart..."):
    strikes_range = np.linspace(S * 0.8, S * 1.2, 25)
    bs_line, tree_line, mc_line = [], [], []
    for k in strikes_range:
        bs_line.append(black_scholes(S, k, T, r, sigma, option_type))
        tree_line.append(binomial_tree(S, k, T, r, sigma, steps,
                                       option_type, american=False))
        mc_p, _ = monte_carlo_antithetic(S, k, T, r, sigma,
                                         n_paths=2000, option_type=option_type)
        mc_line.append(mc_p)

    fig3, ax3 = plt.subplots(figsize=(12, 4))
    ax3.plot(strikes_range, bs_line,   color='green',     linewidth=2.5,
             label='Black-Scholes')
    ax3.plot(strikes_range, tree_line, color='royalblue', linewidth=2,
             linestyle='--', label='Binomial Tree')
    ax3.plot(strikes_range, mc_line,   color='tomato',    linewidth=2,
             linestyle=':', label='Monte Carlo')
    ax3.axvline(S, color='gray', linewidth=1, linestyle=':',
                label=f'Current price ${S:.0f}')
    ax3.set_xlabel('Strike Price ($)')
    ax3.set_ylabel('Option Price ($)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    st.pyplot(fig3)
    plt.close()

# ── Footer ────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("Built with Python · Black-Scholes · Binomial Tree · Monte Carlo · yfinance · Streamlit")
