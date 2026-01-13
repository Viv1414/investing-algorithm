#These are the libraries you can use.  You may add any libraries directy related to threading if this is a direction
#you wish to go (this is not from the course, so it's entirely on you if you wish to use threading).  Any
#further libraries you wish to use you must email me, james@uwaterloo.ca, for permission.

from IPython.display import display, Math, Latex

import pandas as pd
import numpy as np
import numpy_financial as npf
import yfinance as yf
import matplotlib.pyplot as plt
import random
from datetime import datetime


#################################################

filename = "Tickers.csv"
tickers = pd.read_csv(filename, header=None, names=['Ticker'])
tickers.head()

#################################################

history = {}

def averageDailyVolume(ticker):
    start_date = "2024-10-01"
    end_date = "2025-09-30"

    history[ticker.ticker] = ticker.history(start=start_date, end=end_date)

    daily_volume = history[ticker.ticker]['Volume']
    daily_volume.index = daily_volume.index.tz_localize(None)

    # Create a seperate volume dataframe indexed by month
    volume_df = daily_volume.to_frame()
    volume_df['Months'] = volume_df.index.to_period('M')

    # Make it so that the daily volume is in the right time format 
    daily_volume.index = pd.to_datetime(daily_volume.index)
    daily_volume.index = daily_volume.index.strftime('%Y-%m-%d') 
    volume_df.index = pd.to_datetime(volume_df.index)
    volume_df.index = volume_df.index.strftime('%Y-%m-%d') 

    # Assigning the monthly counts for the volume by the months and volume in the df
    monthly_counts = volume_df.groupby('Months')['Volume'].count()
    valid_months = monthly_counts[monthly_counts >= 18].index
    valid_vol_df = volume_df[volume_df['Months'].isin(valid_months)]
    
    # Creating an empty list called volumes to append the volumes of each stock into
    volumes = []
    for volume in valid_vol_df['Volume']:
        volumes.append(volume)
    
    #Compute the average daily volume as the mean of the list
    average_daily_vol = np.mean(volumes)
    return average_daily_vol
    

#################################################

# Assign day 1 and day 15 of our period for our trading algorithim (Momentum Trading)
day1 = "2025-12-16" 
day15 = "2026-01-06"

# Function to calculate financial indicators for scoring
def scoring1(ticker):
    # Assign the start day and end day as date 1 and day 15
    start_date = day1
    end_date = day15

    history[ticker.ticker] = ticker.history(start=start_date, end=end_date)
    daily_close = history[ticker.ticker]['Close']
    daily_volume = history[ticker.ticker]['Volume']
    
    # Localize the close and volume
    daily_close.index = daily_close.index.tz_localize(None)
    daily_volume.index = daily_volume.index.tz_localize(None)

    # Index the daily close and volume to date time
    daily_close.index = pd.to_datetime(daily_close.index)
    daily_close.index = daily_close.index.strftime('%Y-%m-%d') 
    daily_volume.index = pd.to_datetime(daily_volume.index)
    daily_volume.index = daily_volume.index.strftime('%Y-%m-%d') 

    price_change = daily_close.pct_change(fill_method=None)
    price_change.drop(index=price_change.index[0], inplace=True)
    volume_change = daily_volume.pct_change(fill_method=None)
    volume_change.drop(index=volume_change.index[0], inplace=True)
    
    # Average price and volume roc is the mean *100
    avg_price_roc = np.mean(price_change)*100
    avg_vol_roc = np.mean(volume_change)*100

    #Calculate the RSI
    delta = daily_close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    # Rolling averages over 7 days
    window = 7
    avg_gain = gain.rolling(window=window, min_periods=window).mean()
    avg_loss = loss.rolling(window=window, min_periods=window).mean()

    # RSI = 100 - (100 / (1 + avgain/avgloss))
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    latest_rsi = rsi.iloc[-1]

    # SMA
    sma_7 = daily_close.rolling(window=7).mean().iloc[-1]

    # Last closing price
    last_close = daily_close.iloc[-1].round(2)

    # SMA trend compares last closing price to SMA
    sma_trend_strength = ((sma_7 - last_close)/ last_close) * 100
    

    return avg_price_roc, avg_vol_roc, latest_rsi, sma_7, sma_trend_strength


#################################################


# Make tickers_df all of the info we have so far on the tickers
tickers_df = pd.DataFrame(columns=[
    'Ticker', 'Sector', 'Market Cap', 'Country', 'Market',
    'Avg Daily Vol', 'Beta',
    'Price % ROC', 'Vol % ROC',
    'RSI', 'SMA', 'SMA Trend'
])

# counter for df rows
row = 0
for ticker_sym in tickers['Ticker']:
    ticker_sym = ticker_sym.strip()
    ticker = yf.Ticker(ticker_sym)
    # Catch invalid tickers (exceptions)
    try:
        # Assign the metrics and output the data from the scoring function
        price_roc, vol_roc, rsi_val, sma_val, sma_trend = scoring1(ticker)
        tickers_df.loc[row] = {
        'Ticker': ticker_sym,
        'Sector': ticker.info['sector'],
        'Market Cap': ticker.info['marketCap'],
        'Country': ticker.info['country'],
        'Market': ticker.info['market'],
        'Avg Daily Vol': averageDailyVolume(ticker),
        'Beta': ticker.info['beta'],
        'Price % ROC': price_roc.round(3),
        'Vol % ROC': vol_roc.round(3),
        'RSI': rsi_val.round(3),
        'SMA': sma_val.round(3),
        'SMA Trend': sma_trend.round(3)
        }
        row+= 1
    except:
        print(f"{ticker_sym} invalid, skipping...")
# Output tickers df
tickers_df.head()

#################################################

# Make filtered according to metrics needed such as average daily volume country market etc
filtered_df = tickers_df[(tickers_df["Country"] == 'Canada') | (tickers_df["Country"] == "United States")].reset_index(drop=True)
filtered_df = filtered_df[(filtered_df["Market"] == 'ca_market') | (filtered_df["Market"] == "us_market")].reset_index(drop=True)
filtered_df = filtered_df[filtered_df["Avg Daily Vol"] > 5000000].reset_index(drop=True)
filtered_df.head()


#################################################


# Points scoring function
def get_score(ticker_df):
    ticker_df['Score'] = (
        # 1: Momentum (75%) since momentum
        350 * bounded_score(ticker_df['Price % ROC'], 0, 1.2) +
        250 * bounded_score(ticker_df['RSI'], 40, 80) +
        150 * bounded_score(ticker_df['SMA Trend'], 0.5, -2) + 
        
        # 2: Volume (20%) 
        200 * bounded_score(ticker_df['Vol % ROC'], 0, 7) + 

        # 3: Volatility (5%) 
        50 * bounded_score(ticker_df['Beta'], 0.5, 1.5)
        )

# Score is calculated linearly between min and max values
def bounded_score(col, min, max):
    return np.round(np.clip((col - min) / (max - min), 0, 1), 3)


#################################################

get_score(filtered_df)
filtered_df = filtered_df.sort_values(by='Score', ascending=False).reset_index(drop=True)
filtered_df.head()


#################################################

# Create a function that finds the tier that each stock is in
def find_tier(tiers):
    # return the first tier index where the count (tier[0]) is > 0
    for i, tier in enumerate(tiers):
        if tier[0] > 0:
            return i
    # fallback if no tier met the condition
    return False

def find_percent_tier(percent):
    # simple allocation policy for additional tickers
    if percent <= 5:
        return 2
    elif percent <= 10:
        return 1
    return 0


#################################################

def make_portfolio(df):
    portfolio = {}
    industry_set = {}

    # Tiers:
    # 4 stocks at 15%
    # 2 stocks at 10%
    # 4 stocks at 5%
    tiers = [(4, 15), (2, 10), (4, 5)]

    for _, row in df.iterrows():

        # Find available tiers, break when portfolio is full
        tier = find_tier(tiers)
        if tier is False:
            break
        percent = tiers[tier][1]

        # Store industry percentages
        if row["Sector"] not in industry_set:
            portfolio[row["Ticker"]] = percent
            industry_set[row["Sector"]] = percent
            tiers[tier] = (tiers[tier][0] - 1, tiers[tier][1])

        else:
            industry_cap = 40 - industry_set[row["Sector"]]
            if industry_cap <= 0:
                    continue
            if percent > industry_cap:
                percent = industry_cap
                tier = find_percent_tier(percent)
            portfolio[row["Ticker"]] = percent
            industry_set[row["Sector"]] += percent
            tiers[tier] = (tiers[tier][0] - 1, tiers[tier][1])


    return portfolio, industry_set
        
#################################################

portfolio, industries = make_portfolio(filtered_df)
print(portfolio)
print(industries)


#################################################

# Assign the start and end date
start_date = day1
end_date = day15

# call the exchange rate 
fx_rate = float(yf.Ticker("CAD=X").history(start=start_date, end=end_date)["Close"].iloc[-1])
portfolio_capital = 1_000_000-(2.15*fx_rate)

# Make an empty list and assign the stock value to 0
records = []
total_stock_value = 0

# For loop for ticker and weight iterating through the portfolio items
for ticker, weight in portfolio.items():

    t = yf.Ticker(ticker)
    hist = t.history(start=start_date, end=end_date)
    last_close = hist["Close"].iloc[-1]
    currency = t.info.get("currency", "USD")

    # Convert price to CAD
    if currency == "USD":
        price_cad = last_close * fx_rate
    else:
        price_cad = last_close

    # Allocate the capital to each stock
    allocation = portfolio_capital * (weight / 100)
    shares = allocation / price_cad
    total_stock_value += price_cad*shares
    value_cad = shares * price_cad

    # Append the info gathered into records
    records.append({
        "Ticker": ticker,
        "Price (CAD)": price_cad,
        "Currency": currency,
        "Shares": shares, 
        "Value (CAD)": value_cad,                     
        "Weight (%)": weight
    })

# Convert to DF for fee calculation
Portfolio_Final = pd.DataFrame(records)


# Apply portfolio-level fee rule
total_shares = Portfolio_Final["Shares"].sum()
# If total shares > 2150 apply base fee if not use the 0.001 usd fee
if total_shares > 2150:
    total_fee_usd = 2.15
else:
    total_fee_usd = total_shares * 0.001
# Convert total fees to canadian
total_fee_cad = round(total_fee_usd * fx_rate, 4)

# Round outputs
Portfolio_Final["Shares"] = Portfolio_Final["Shares"].round(4)
Portfolio_Final["Value (CAD)"] = Portfolio_Final["Value (CAD)"].round(2)
Portfolio_Final["Price (CAD)"] = Portfolio_Final["Price (CAD)"].round(2)
    
# Sort for clean output
Portfolio_Final = Portfolio_Final.sort_values("Weight (%)", ascending=False).reset_index(drop=True)

Portfolio_Final

#################################################

rounded_stock_value = 0
for i in range(len(Portfolio_Final)):
    row = Portfolio_Final.iloc[i]
    rounded_stock_value += row['Value (CAD)']
    
# Find the total and rounded portfolio value of the portfolio
total_portfolio_value = total_stock_value
rounded_portfolio_value = rounded_stock_value
print(f"Rounded Portfolio Value: {rounded_portfolio_value.round(2)}")
print(f"Actual Portfolio Value: {total_portfolio_value.round(2)}")

#################################################

# Export the stock ticker and shares into a csv file
stocks_csv = Portfolio_Final[["Ticker", "Shares"]]
stocks_csv.to_csv("Portfolio.csv",index=False)