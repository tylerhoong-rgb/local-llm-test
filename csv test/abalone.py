import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


abalone_data = pd.read_csv("abalone.csv")
abalone_data = pd.get_dummies(abalone_data, columns=["type"], drop_first=True)  # Encoding categorical variables

X = abalone_data.drop("rings", axis=1)  # Features
y = abalone_data["rings"]  # Target variable

# Split df into train and test sets, target is churn, stratified 80/20
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize the Linear Regression model
model = LinearRegression()

# Fit the model on the training data
model.fit(X_train, y_train)

# Make predictions on the test data
y_pred = model.predict(X_test)

# Calculate the R-squared score to evaluate the model
r2 = r2_score(y_test, y_pred)
print(f"R-squared score: {r2:.2f}")






