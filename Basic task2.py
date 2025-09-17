# Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Load a dataset
# Example: Using a simple dataset (house prices vs. size)
data = {
    "HouseSize": [650, 800, 1000, 1200, 1500, 1800, 2000, 2200, 2500, 3000],
    "Price": [70000, 85000, 100000, 120000, 150000, 180000, 200000, 220000, 250000, 300000]
}

df = pd.DataFrame(data)

# Step 2: Preprocess the data
X = df[["HouseSize"]]   # Independent variable
y = df["Price"]         # Dependent variable

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 3: Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 4: Interpret Model Coefficients
print("Intercept:", model.intercept_)
print("Coefficient:", model.coef_[0])

# Step 5: Evaluate Model
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Squared Error (MSE):", mse)
print("R-squared:", r2)

# Step 6: Predict for new data
new_size = pd.DataFrame({"HouseSize": [2000]})
predicted_price = model.predict(new_size)
print("Predicted Price for 2000 sq.ft house:", predicted_price[0])
