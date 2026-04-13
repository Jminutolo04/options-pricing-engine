# Options Pricing Engine

A full-stack quantitative finance application built in Python that prices options using three different models with live market data.

## Features

- **Black-Scholes Model** — closed-form option pricing with all five Greeks (Delta, Gamma, Vega, Theta, Rho)
- **Binomial Tree Model** — Cox-Ross-Rubinstein tree for both European and American options, with early exercise boundary visualization
- **Monte Carlo Simulation** — 10,000+ path simulation using Geometric Brownian Motion with antithetic variance reduction
- **Exotic Options** — Asian, Barrier, and Lookback option pricing
- **Live Market Data** — real-time stock prices via yfinance
- **Interactive Dashboard** — Streamlit web app with live sliders and real-time pricing

## Models

| Model | European | American | Exotic |
|-------|----------|----------|--------|
| Black-Scholes | Yes | No | No |
| Binomial Tree | Yes | Yes | No |
| Monte Carlo | Yes | No | Yes |

## How to Run

```bash
# Install dependencies
pip install numpy scipy matplotlib pandas jupyter yfinance streamlit

# Launch the dashboard
streamlit run dashboard.py
```

## Project Structure
## Technologies

Python · NumPy · SciPy · Matplotlib · Pandas · yfinance · Streamlit

## Author

Joseph Minutolo
