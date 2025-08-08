# -*- coding: utf-8 -*-
"""Traffic Pattern Analysis Project.ipynb



import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Load data
df = pd.read_csv('/content/Banglore_traffic_Dataset.csv')

# Encode categorical variables
label_enc = LabelEncoder()
df['Weather Conditions'] = label_enc.fit_transform(df['Weather Conditions'])
df['Roadwork and Construction Activity'] = label_enc.fit_transform(df['Roadwork and Construction Activity'])

# Features and target
features = ['Traffic Volume', 'Average Speed', 'Travel Time Index', 'Road Capacity Utilization',
            'Incident Reports', 'Environmental Impact', 'Public Transport Usage',
            'Traffic Signal Compliance', 'Parking Usage', 'Pedestrian and Cyclist Count',
            'Weather Conditions', 'Roadwork and Construction Activity']
target = 'Congestion Level'

X = df[features]
y = df[target]

# Scale
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Random Forest
rf = RandomForestRegressor()
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

# XGBoost
xgb = XGBRegressor()
xgb.fit(X_train, y_train)
xgb_preds = xgb.predict(X_test)

print("RF R2:", r2_score(y_test, rf_preds))
print("XGB R2:", r2_score(y_test, xgb_preds))

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# MLP Model
model = Sequential([
    Dense(64, input_dim=X_train.shape[1], activation='relu'),
    Dropout(0.3),
    Dense(32, activation='relu'),
    Dropout(0.2),
    Dense(1)  # Regression
])

model.compile(optimizer='adam', loss='mse', metrics=['mae'])
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2)

import numpy as np
from sklearn.preprocessing import MinMaxScaler

df2 = pd.read_csv('/content/traffic.csv')
df2['DateTime'] = pd.to_datetime(df2['DateTime'])
df2.sort_values(by='DateTime', inplace=True)

# Group by time for a junction (1)
df_junc = df2[df2['Junction'] == 1][['DateTime', 'Vehicles']].set_index('DateTime')
scaler = MinMaxScaler()
scaled_vehicles = scaler.fit_transform(df_junc[['Vehicles']])

# Create sequences
def create_seq(data, n_steps):
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i])
        y.append(data[i])
    return np.array(X), np.array(y)

n_steps = 24
X_lstm, y_lstm = create_seq(scaled_vehicles, n_steps)
X_lstm = X_lstm.reshape((X_lstm.shape[0], X_lstm.shape[1], 1))

# LSTM model
model_lstm = Sequential([
    tf.keras.layers.LSTM(64, return_sequences=True, input_shape=(n_steps, 1)),
    tf.keras.layers.LSTM(32),
    tf.keras.layers.Dense(1)
])

model_lstm.compile(optimizer='adam', loss='mse')
history_lstm = model_lstm.fit(X_lstm, y_lstm, epochs=20, batch_size=32)

import matplotlib.pyplot as plt

# y_test and rf_preds, xgb_preds from your model predictions
plt.figure(figsize=(14, 6))
plt.plot(y_test.values[:100], label='Actual Congestion', marker='o')
plt.plot(rf_preds[:100], label='RF Prediction', linestyle='--')
plt.plot(xgb_preds[:100], label='XGB Prediction', linestyle='--')
plt.title('Actual vs Predicted Congestion Level (First 100 Samples)')
plt.xlabel('Sample Index')
plt.ylabel('Congestion Level')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

import matplotlib.pyplot as plt

# Plot the training loss
plt.plot(history_lstm.history['loss'])
plt.title('LSTM Model Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.grid(True)
plt.show()

# Make predictions
predicted_vehicles = model_lstm.predict(X_lstm)

# Inverse scale the predictions and actual values
predicted_vehicles = scaler.inverse_transform(predicted_vehicles)
actual_vehicles = scaler.inverse_transform(y_lstm.reshape(-1, 1))

# Plot the actual vs predicted values
plt.figure(figsize=(10,6))
plt.plot(df_junc.index[n_steps:], actual_vehicles, label='Actual Vehicles', color='blue')
plt.plot(df_junc.index[n_steps:], predicted_vehicles, label='Predicted Vehicles', color='red')
plt.title('Actual vs Predicted Vehicles for Junction 1')
plt.xlabel('DateTime')
plt.ylabel('Number of Vehicles')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

!pip install keplergl
!pip install pydeck

import pandas as pd
from keplergl import KeplerGl

# Sample synthetic coordinates for plotting — replace with actual
df_map = df.iloc[:100].copy()
df_map['latitude'] = 12.97 + 0.01 * np.random.randn(len(df_map))
df_map['longitude'] = 77.59 + 0.01 * np.random.randn(len(df_map))
df_map['predicted_congestion'] = rf_preds[:100]

# Save as CSV and visualize
df_map[['latitude', 'longitude', 'predicted_congestion']].to_csv('congestion_predictions.csv', index=False)

# Load into Kepler
map_ = KeplerGl(height=600)
map_.add_data(data=df_map, name='Traffic Congestion Prediction')
map_.save_to_html(file_name='kepler_map.html')
map_

from google.colab import output
output.enable_custom_widget_manager()

