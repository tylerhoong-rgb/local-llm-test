import pandas as pd

# Load the data
weather_data = pd.read_csv('weather.csv')

#variable names: date  precipitation  temp_max  temp_min  wind  weather
#predict weather: ['drizzle', 'rain', 'sun', 'snow', 'fog']

# Preprocess the data
# Convert date to datetime
weather_data['date'] = pd.to_datetime(weather_data['date'])
