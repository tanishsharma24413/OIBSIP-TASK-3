import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error

# Step 1: Create a small custom dataset
data = {
    "Year": [2015, 2017, 2012, 2019, 2014, 2016, 2018, 2020, 2013, 2011],
    "Present_Price": [5.59, 9.54, 7.60, 12.50, 3.20, 6.80, 10.00, 15.00, 4.50, 2.80],
    "Kms_Driven": [27000, 43000, 69000, 25000, 52000, 35000, 31000, 15000, 48000, 72000],
    "Owner": [0, 1, 0, 0, 0, 0, 1, 0, 0, 1],
    "Selling_Price": [3.35, 5.00, 2.90, 9.50, 2.10, 4.80, 6.50, 11.00, 2.50, 1.50]
}

df = pd.DataFrame(data)
print("Dataset:\n", df)

# Step 2: Features and target
X = df[["Year", "Present_Price", "Kms_Driven", "Owner"]]
y = df["Selling_Price"]

# Step 3: Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Step 4: Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predictions
y_pred = model.predict(X_test)

# Step 6: Evaluation
print("\nR² Score:", r2_score(y_test, y_pred))
print("Mean Absolute Error:", mean_absolute_error(y_test, y_pred))

# Step 7: Predict a new car’s price
# Example: Year=2018, Present_Price=8.5 lakhs, Kms_Driven=40000, Owner=0
sample = np.array([[2018, 8.5, 40000, 0]])
predicted_price = model.predict(sample)[0]
print("\nPredicted Price for sample car:", round(predicted_price, 2), "lakhs")
