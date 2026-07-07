from sklearn.datasets import fetch_california_housing
import pandas as pd

# Dataset load
housing = fetch_california_housing()

# Convert into table format
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Add target column (house price)
df["Price"] = housing.target

# Show first 5 rows
print(df.head())
print(df.info())
print(df.describe())

# Input data (features)
X = df.drop("Price", axis=1)

# Output data (target)
y = df["Price"]

print(X.head())
print(y.head())

#train/test split
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

#linear progression model
from sklearn.linear_model import LinearRegression

# Create model
model = LinearRegression()

# Train the model

model.fit(X_train, y_train)

print("Model trained successfully")


#prediction
predictions = model.predict(X_test)

print(predictions[:5])

from sklearn.metrics import mean_absolute_error,mean_squared_error, r2_score
import numpy as np

# Calculate errors
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

# Print results
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)

import matplotlib.pyplot as plt

# Scatter plot
plt.scatter(y_test, predictions)

# Labels
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")

# Title
plt.title("Actual vs Predicted House Prices")

# Show graph
plt.show()