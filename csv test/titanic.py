import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# Load data (keeping your lowercase column names)
titanic_data = pd.read_csv('titanic.csv')

print("Original columns:", titanic_data.columns.tolist())
print("\nData shape:", titanic_data.shape)

# Feature engineering - keeping lowercase column names
# Added +1 to family size because sib_sp and parch don't include the passenger themselves
titanic_data['family_size'] = titanic_data['sib_sp'] + titanic_data['parch'] + 1
titanic_data['is_alone'] = (titanic_data['family_size'] == 1).astype(int)

# Extract Title from name
titanic_data['title'] = titanic_data['name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
title_mapping = {
    'Lady': 'Rare', 'Countess': 'Rare', 'Capt': 'Rare', 'Col': 'Rare', 
    'Don': 'Rare', 'Dr': 'Rare', 'Major': 'Rare', 'Rev': 'Rare', 
    'Sir': 'Rare', 'Jonkheer': 'Rare', 'Dona': 'Rare', 'Ms': 'Miss', 'Mlle': 'Miss', 'Mme': 'Mrs'
}
titanic_data['title'] = titanic_data['title'].replace(title_mapping)
titanic_data['title'] = titanic_data['title'].fillna('Rare')

# Age binning (added np.inf to prevent NaN for ages > 60)
bins = (-1, 0, 4, 12, 18, 25, 35, 60, np.inf)
labels = ['Baby', 'Child', 'Teenager', 'Student', 'YoungAdult', 'Adult', 'Senior', 'Elderly']
titanic_data['age_group'] = pd.cut(titanic_data['age'], bins=bins, labels=labels)

# Drop unnecessary columns (using lowercase)
titanic_data = titanic_data.drop(['name', 'sib_sp', 'parch', 'ticket', 'cabin', 'embarked'], axis=1)
titanic_data = titanic_data.dropna(subset=['survived'])

# Map target variable (mapping your "Yes"/"No" values to 1/0)
y = titanic_data['survived'].map({"Yes": 1, "No": 0})
X = titanic_data.drop('survived', axis=1)

# Encode categorical variables (sex, title, age_group) into numeric dummies for XGBoost
X = pd.get_dummies(X, columns=['sex', 'title', 'age_group'], drop_first=True)

print("\nFeatures after preprocessing:")
print(X.columns.tolist())
print("\nTarget distribution:")
print(y.value_counts())

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize XGBoost model
xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42
)

# Train model
xgb_model.fit(X_train, y_train)

# Make predictions
y_pred = xgb_model.predict(X_test)

# Evaluate model
print("\nXGBoost Model Evaluation:")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))