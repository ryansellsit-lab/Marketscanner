import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import norm

def run_market_scanner(target_gain=0.10, window_hours=5):
    # 1. DEFINE THE UNIVERSE (S&P 500 + Global Titans)
    print("Initializing Market Universe...")
    
    # Get S&P 500 Tickers
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    sp500_table = pd.read_html(url)
    sp500_tickers = sp500_table[0]['Symbol'].replace('.', '-').tolist()
    
    # Add Global Mega-Caps (> $500B)
    global_titans = [
        "NVDA", "AAPL", "GOOGL", "MSFT", "AMZN", "TSM", "META", "AVGO", 
        "TSLA", "BRK-B", "WMT", "LLY", "JPM", "V", "MA", "ORCL", 
        "ASML", "COST", "TCEHY", "SSNLF", "XOM", "JNJ", "PG", "AMD", "COIN", "MSTR"
    ]
    
    # Combine and remove duplicates
    full_watchlist = list(set(sp500_tickers + global_titans))
    
    print(f"Scanning {len(full_watchlist)} stocks for a {target_gain*100}% move probability...")
    
    potential_trades = []

    # 2. DOWNLOAD HISTORICAL & REAL-TIME DATA
    # We use 1h intervals to calculate volatility for the 5-hour window
    for i in range(0, len(full_watchlist), 50):
        chunk = full_watchlist[i:i+50]
        data = yf.download(chunk, period="60d", interval="1h", group_by='ticker', threads=True, progress=False)
        
        for ticker in chunk:
            try:
                df = data[ticker].dropna()
                if len(df) < 20: continue
                
                # 3. STATISTICAL CALCULATIONS
                df['Returns'] = df['Close'].pct_change()
                hourly_vol = df['Returns'].std()
                
                # Risk scales with the square root of time (5-hour window)
                projected_vol = hourly_vol * np.sqrt(window_hours)
                
                # Calculate Probability of hitting the target gain
                # (1 - Cumulative Distribution Function)
                prob_of_gain = 1 - norm.cdf(target_gain, loc=df['Returns'].mean() * window_hours, scale=projected_vol)
                
                # 4. MOMENTUM & VOLUME FILTERS
                last_close = df['Close'].iloc[-1]
                prev_close = df['Close'].iloc[-2]
                current_change = ((last_close - prev_close) / prev_close) * 100
                
                volume = df['Volume'].iloc[-1]
                avg_volume = df['Volume'].mean()
                rel_volume = volume / avg_volume

                # Only include if there is a non-zero probability or significant current momentum
                if prob_of_gain > 0.0001 or current_change > 2.0:
                    potential_trades.append({
                        'Ticker': ticker,
                        'Price': round(last_close, 2),
                        'Today %': round(current_change, 2),
                        'Rel Vol': round(rel_volume, 2),
                        'Prob of 10% Move': f"{prob_of_gain * 100:.4f}%"
                    })
            except:
                continue

    # 5. SORT AND DISPLAY
    results_df = pd.DataFrame(potential_trades)
    if not results_df.empty:
        # Sort by Probability first, then Volume
        return results_df.sort_values(by='Prob of 10% Move', ascending=False).head(20)
    else:
        return "No high-probability setups found."

# RUN COMMAND
if __name__ == "__main__":
    final_results = run_market_scanner()
    print("\n--- TOP TRADING OPPORTUNITIES FOR TOMORROW MORNING ---")
    print(final_results)
