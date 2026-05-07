import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
import matplotlib.pyplot as plt

# Load the dataset
data = pd.read_csv('lephia2020adultbio.csv')

# Remove leading and trailing spaces from column names
data.columns = data.columns.str.strip()

# PREPROCESSING
# Filling Empty values with '0's
data.fillna(0, inplace=True)

# Drop unnecessary columns
columns_to_drop = ['country', 'year', 'householdid', 'personid', 'centroidid', 'bt_status', 'district']
if all(col in data.columns for col in columns_to_drop):
    data.drop(columns=columns_to_drop, axis=1, inplace=True)
else:
    print("One or more columns not found in DataFrame.")

# Filter the dataset to include only HIV-positive individuals
hiv_positive_data = data[data['hivstatusfinal'] == 1].copy()

# Drop the 'hivstatusfinal' column since all remaining individuals are HIV-positive
hiv_positive_data.drop(columns=['hivstatusfinal'], inplace=True)

# Feature Engineering
# Changed to data variable again
data = hiv_positive_data

# Encoding dtype "objects" to numeric before splitting the data
label_encoder = LabelEncoder()
for column in data.columns:
    if data[column].dtype == 'object':
        data[column] = label_encoder.fit_transform(data[column])

# Splitting features and target variable
target_column = 'vls'
X = data.drop(columns=[target_column])
y = data[target_column]

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Select the any row of the filtered dataset
random_row = hiv_positive_data.iloc[1:2]

# Extract features and target from the selected row
random_row_features = random_row.drop(columns=[target_column])
random_row_target = random_row[target_column].values[0]

print("Random Row from Data (features):\n", random_row_features)
print(f"Actual Value for Random Row ({target_column}):", random_row_target)

# Function to plot pie charts
def plot_pie_chart(y_true, y_pred, title):
    labels = ['Suppressed (<1000)', 'Unsuppressed (≥1000)']
    true_counts = [sum(y_true == 1), sum(y_true == 2)]
    pred_counts = [sum(y_pred == 1), sum(y_pred == 2)]

    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    axs[0].pie(true_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['lightblue', 'lightcoral'])
    axs[0].set_title('True Labels')

    axs[1].pie(pred_counts, labels=labels, autopct='%1.1f%%', startangle=90, colors=['lightgreen', 'lightpink'])
    axs[1].set_title('Predicted Labels')

    plt.suptitle(title)
    plt.show()

# Instantiate the Decision Tree Classifier model
dt_model = DecisionTreeClassifier(random_state=42)

# Train the Decision Tree model
dt_model.fit(X_train, y_train)

# Predictions using the Decision Tree model
y_pred_dt = dt_model.predict(X_test)

# Evaluate the Decision Tree model
accuracy_dt = accuracy_score(y_test, y_pred_dt)
classification_report_dt = classification_report(y_test, y_pred_dt)

print("\nDecision Tree Model:")
print("Accuracy:", accuracy_dt)
print("Classification Report:\n", classification_report_dt)

# Predict using the random row for Decision Tree model
y_pred_dt_random = dt_model.predict(random_row_features)
print("Decision Tree Prediction for Random Row:", y_pred_dt_random[0])

# Plot pie chart for Decision Tree model
plot_pie_chart(y_test, y_pred_dt, "Decision Tree Model")

# Instantiate the Support Vector Machine Classifier model
svm_model = SVC()

# Train the SVM model
svm_model.fit(X_train, y_train)

# Predictions using the SVM model
y_pred_svm = svm_model.predict(X_test)

# Evaluate the SVM model
accuracy_svm = accuracy_score(y_test, y_pred_svm)
classification_report_svm = classification_report(y_test, y_pred_svm)

print("\nSupport Vector Machine Model:")
print("Accuracy:", accuracy_svm)
print("Classification Report:\n", classification_report_svm)

# Predict using the random row for SVM model
y_pred_svm_random = svm_model.predict(random_row_features)
print("SVM Prediction for Random Row:", y_pred_svm_random[0])

# Plot pie chart for SVM model
plot_pie_chart(y_test, y_pred_svm, "Support Vector Machine Model")

# Instantiate the Logistic Regression model
lr_model = LogisticRegression()

# Train the Logistic Regression model
lr_model.fit(X_train, y_train)

# Predictions using the Logistic Regression model
y_pred_lr = lr_model.predict(X_test)

# Evaluate the Logistic Regression model
accuracy_lr = accuracy_score(y_test, y_pred_lr)
classification_report_lr = classification_report(y_test, y_pred_lr)

print("\nLogistic Regression Model:")
print("Accuracy:", accuracy_lr)
print("Classification Report:\n", classification_report_lr)

# Predict using the random row for Logistic Regression model
y_pred_lr_random = lr_model.predict(random_row_features)
print("Logistic Regression Prediction for Random Row:", y_pred_lr_random[0])

# Plot pie chart for Logistic Regression model
plot_pie_chart(y_test, y_pred_lr, "Logistic Regression Model")

# Instantiate the Gradient Boosting Classifier model
gb_model = GradientBoostingClassifier(random_state=42)

# Train the Gradient Boosting model
gb_model.fit(X_train, y_train)

# Predictions using the Gradient Boosting model
y_pred_gb = gb_model.predict(X_test)

# Evaluate the Gradient Boosting model
accuracy_gb = accuracy_score(y_test, y_pred_gb)
classification_report_gb = classification_report(y_test, y_pred_gb)

print("\nGradient Boosting Model:")
print("Accuracy:", accuracy_gb)
print("Classification Report:\n", classification_report_gb)

# Predict using the random row for Gradient Boosting model
y_pred_gb_random = gb_model.predict(random_row_features)
print("Gradient Boosting Prediction for Random Row:", y_pred_gb_random[0])

# Plot pie chart for Gradient Boosting model
plot_pie_chart(y_test, y_pred_gb, "Gradient Boosting Model")
