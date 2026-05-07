import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Load the dataset
data = pd.read_csv('lephia2020adultbio.csv')

# Remove leading and trailing spaces from column names
data.columns = data.columns.str.strip()

# Replace empty strings with NaN
data.replace(' ', np.nan, inplace=True)

# Define columns to encode
columns_to_encode = ['resultvlc', 'plaordbs']

# Convert all other columns to numeric, coercing errors to NaN
for column in data.columns:
    if column not in columns_to_encode:
        data[column] = pd.to_numeric(data[column], errors='coerce')

# Drop unnecessary columns
columns_to_drop = ['country', 'year', 'householdid', 'personid', 'centroidid', 'bt_status', 'district']
data.drop(columns=columns_to_drop, axis=1, inplace=True)

# Filter the dataset to include only HIV-positive individuals
hiv_positive_data = data[data['hivstatusfinal'] == 1].copy()

# Drop the 'hivstatusfinal' column since all remaining individuals are HIV-positive
hiv_positive_data.drop(columns=['hivstatusfinal'], inplace=True)

# Fill NaN values in all columns with 0
hiv_positive_data.fillna(0, inplace=True)

# Encoding the specific object columns and store encoders for decoding
label_encoders = {}
for column in columns_to_encode:
    if column in hiv_positive_data.columns:
        le = LabelEncoder()
        hiv_positive_data[column] = le.fit_transform(hiv_positive_data[column].astype(str))
        label_encoders[column] = le

# Use 'vls' column as the target
target_column = 'vls'
X = hiv_positive_data.drop(columns=[target_column])
y = hiv_positive_data[target_column]

# Ensure the target column is numeric
y = pd.to_numeric(y, errors='coerce')

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Check if there are any NaNs or infinities in the features or target after splitting
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)
print("Checking for NaNs or Infinities...")
print("NaNs in X:", X.isna().sum().sum())
print("Infinities in X:", np.isinf(X).sum().sum())
print("NaNs in y:", y.isna().sum().sum())
print("Infinities in y:", np.isinf(y).sum().sum())
print("Shape of X_train:", X_train.shape)
print("Shape of y_train:", y_train.shape)
print("Shape of X_test:", X_test.shape)
print("Shape of y_test:", y_test.shape)

# Instantiate the Decision Tree Classifier model
dt_model = DecisionTreeClassifier(random_state=42)

# Train the Decision Tree model
dt_model.fit(X_train, y_train)

# Predictions using the Decision Tree model
y_pred_dt = dt_model.predict(X_test)

# Evaluate the Decision Tree model
print("\nDecision Tree Model:")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print("Classification Report:\n", classification_report(y_test, y_pred_dt))

# Instantiate the Gradient Boosting Classifier model
gb_model = GradientBoostingClassifier(random_state=42)

# Train the Gradient Boosting model
gb_model.fit(X_train, y_train)

# Predictions using the Gradient Boosting model
y_pred_gb = gb_model.predict(X_test)

# Evaluate the Gradient Boosting model
print("\nGradient Boosting Model:")
print("Accuracy:", accuracy_score(y_test, y_pred_gb))
print("Classification Report:\n", classification_report(y_test, y_pred_gb))

# Instantiate the Logistic Regression model
lr_model = LogisticRegression(max_iter=1000, random_state=42)

# Train the Logistic Regression model
lr_model.fit(X_train, y_train)

# Predictions using the Logistic Regression model
y_pred_lr = lr_model.predict(X_test)

# Evaluate the Logistic Regression model
print("\nLogistic Regression Model:")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print("Classification Report:\n", classification_report(y_test, y_pred_lr))
