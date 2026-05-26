import pandas as pd
from prophet import Prophet

# Load dataset
df = pd.read_csv("data/sales.csv")

# Rename columns for Prophet
df.columns = ['ds', 'y']

# Convert date column
df['ds'] = pd.to_datetime(df['ds'])

# Create model
model = Prophet()

# Train model
model.fit(df)

# Future prediction for next 6 months
future = model.make_future_dataframe(periods=6, freq='M')

# Forecast
forecast = model.predict(future)

# Print output
print(forecast[['ds', 'yhat']].tail(6))