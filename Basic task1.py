# Task 1: Data Preprocessing for Machine Learning

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder, StandardScaler

# -------------------------------
# Step 1: Load Dataset (example dataset)
# -------------------------------
data = {
    'Name': ['A', 'B', 'C', 'D', 'E'],
    'Age': [25, np.nan, 35, 40, np.nan],  # missing values
    'Gender': ['Male', 'Female', 'Female', 'Male', 'Female'],
    'Salary': [50000, 60000, 65000, np.nan, 58000],  # missing value
    'Purchased': ['Yes', 'No', 'Yes', 'No', 'Yes']
}

df = pd.DataFrame(data)
print("Original Data:\n", df)

# -------------------------------
# Step 2: Handle Missing Data
# -------------------------------
df['Age'].fillna(df['Age'].mean(), inplace=True)       # fill missing ages with mean
df['Salary'].fillna(df['Salary'].median(), inplace=True)  # fill missing salary with median
print("\nAfter Handling Missing Data:\n", df)

# -------------------------------
# Step 3: Encode Categorical Variables
# -------------------------------
# Option 1: One-Hot Encoding for Gender
df = pd.get_dummies(df, columns=['Gender'], drop_first=True)

# Option 2: Label Encoding for Purchased
label_encoder = LabelEncoder()
df['Purchased'] = label_encoder.fit_transform(df['Purchased'])
print("\nAfter Encoding Categorical Variables:\n", df)

# -------------------------------
# Step 4: Normalize/Standardize Numerical Features
# -------------------------------
scaler = StandardScaler()
df[['Age', 'Salary']] = scaler.fit_transform(df[['Age', 'Salary']])
print("\nAfter Normalization:\n", df)

# -------------------------------
# Step 5: Split into Train and Test Sets
# -------------------------------
X = df.drop('Purchased', axis=1)
y = df['Purchased']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nTraining Features:\n", X_train)
print("\nTesting Features:\n", X_test)
print("\nTraining Labels:\n", y_train)
print("\nTesting Labels:\n", y_test)


