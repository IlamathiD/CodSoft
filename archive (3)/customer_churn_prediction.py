import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

data = pd.read_csv("archive (3)/Churn_Modelling.csv")

print("\nDATASET PREVIEW \n")

print(data.head())

print("\n DATASET INFO \n")

print(data.info())

print("\n NULL VALUES \n")

print(data.isnull().sum())

for col in ["RowNumber", "CustomerId", "Surname", "customerID"]:
    if col in data.columns:
        data.drop(col, axis=1, inplace=True)

encoder = LabelEncoder()

for column in data.columns:

    if data[column].dtype == "object":

        data[column] = encoder.fit_transform(
            data[column]
        )

target_col = "Churn" if "Churn" in data.columns else "Exited"

X = data.drop(target_col, axis=1)

y = data[target_col]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)

print("Testing Data Shape  :", X_test.shape)

#  LOGISTIC REGRESSION


print("TRAINING LOGISTIC REGRESSION")

lr_model = LogisticRegression()

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    lr_predictions
)

print(
    "Logistic Regression Accuracy :",
    round(lr_accuracy * 100, 2),
    "%"
)

# RANDOM FOREST

print("TRAINING RANDOM FOREST")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_predictions
)

print(
    "Random Forest Accuracy :",
    round(rf_accuracy * 100, 2),
    "%"
)

#  GRADIENT BOOSTING

print("TRAINING GRADIENT BOOSTING")

gb_model = GradientBoostingClassifier()

gb_model.fit(X_train, y_train)

gb_predictions = gb_model.predict(X_test)

gb_accuracy = accuracy_score(
    y_test,
    gb_predictions
)

print(
    "Gradient Boosting Accuracy :",
    round(gb_accuracy * 100, 2),
    "%"
)
# MODEL COMPARISON


comparison = pd.DataFrame({

    "MODEL": [

        "Logistic Regression",
        "Random Forest",
        "Gradient Boosting"

    ],

    "ACCURACY": [

        round(lr_accuracy * 100, 2),
        round(rf_accuracy * 100, 2),
        round(gb_accuracy * 100, 2)

    ]

})

print("\n MODEL COMPARISON\n")

print(comparison)

# BEST MODEL SELECTION


best_accuracy = max(
    lr_accuracy,
    rf_accuracy,
    gb_accuracy
)

if best_accuracy == lr_accuracy:

    best_model = lr_model
    best_name = "Logistic Regression"

elif best_accuracy == rf_accuracy:

    best_model = rf_model
    best_name = "Random Forest"

else:

    best_model = gb_model
    best_name = "Gradient Boosting"


print("\nBEST MODEL :", best_name)

print(
    "BEST ACCURACY :",
    round(best_accuracy * 100, 2),
    "%"
)
print("\n=========== CLASSIFICATION REPORT ===========\n")

if best_name == "Logistic Regression":

    print(
        classification_report(
            y_test,
            lr_predictions
        )
    )

elif best_name == "Random Forest":

    print(
        classification_report(
            y_test,
            rf_predictions
        )
    )

else:

    print(
        classification_report(
            y_test,
            gb_predictions
        )
    )

if best_name == "Logistic Regression":

    cm = confusion_matrix(
        y_test,
        lr_predictions
    )

elif best_name == "Random Forest":

    cm = confusion_matrix(
        y_test,
        rf_predictions
    )

else:

    cm = confusion_matrix(
        y_test,
        gb_predictions
    )

print("CUSTOMER CHURN PREDICTION SYSTEM")



sample_input = X.iloc[0].values.reshape(1, -1)

sample_input = scaler.transform(sample_input)

prediction = best_model.predict(sample_input)

if prediction[0] == 1:

    print("Customer is likely to CHURN")

else:

    print("Customer is likely to STAY")
