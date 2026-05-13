import pandas as pd
import numpy as np
import re
import string

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.preprocessing import LabelEncoder

from sklearn.naive_bayes import MultinomialNB

from sklearn.linear_model import LogisticRegression

from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

import warnings
warnings.filterwarnings("ignore")

data = pd.read_csv("archive (4)/spam.csv", encoding='latin-1')

print("\n DATASET PREVIEW \n")

print(data.head())


data = data[['v1', 'v2']]

data.columns = ['LABEL', 'MESSAGE']


print("\n NULL VALUES \n")

print(data.isnull().sum())

data.dropna(inplace=True)


def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove punctuation
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    return text

data['CLEAN_MESSAGE'] = data['MESSAGE'].apply(clean_text)

print("\n CLEANED TEXT\n")

print(data[['MESSAGE', 'CLEAN_MESSAGE']].head())



encoder = LabelEncoder()

data['LABEL'] = encoder.fit_transform(
    data['LABEL']
)


X = data['CLEAN_MESSAGE']

y = data['LABEL']


vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_tfidf = vectorizer.fit_transform(X)

print("\nTF-IDF Shape :", X_tfidf.shape)



X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape :", X_train.shape)

print("Testing Data Shape  :", X_test.shape)


#  NAIVE BAYES

print("TRAINING NAIVE BAYES MODEL")


nb_model = MultinomialNB()

nb_model.fit(X_train, y_train)

nb_predictions = nb_model.predict(X_test)

nb_accuracy = accuracy_score(
    y_test,
    nb_predictions
)

print(
    "Naive Bayes Accuracy :",
    round(nb_accuracy * 100, 2),
    "%"
)
# LOGISTIC REGRESSION

print("TRAINING LOGISTIC REGRESSION MODEL")

lr_model = LogisticRegression(
    max_iter=1000
)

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

# SUPPORT VECTOR MACHINE

print("TRAINING SUPPORT VECTOR MACHINE")

svm_model = LinearSVC()

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

svm_accuracy = accuracy_score(
    y_test,
    svm_predictions
)

print(
    "SVM Accuracy :",
    round(svm_accuracy * 100, 2),
    "%"
)


comparison = pd.DataFrame({

    "MODEL": [

        "Naive Bayes",
        "Logistic Regression",
        "Support Vector Machine"

    ],

    "ACCURACY": [

        round(nb_accuracy * 100, 2),
        round(lr_accuracy * 100, 2),
        round(svm_accuracy * 100, 2)

    ]

})

print("\nMODEL COMPARISON \n")

print(comparison)



best_accuracy = max(
    nb_accuracy,
    lr_accuracy,
    svm_accuracy
)

if best_accuracy == nb_accuracy:

    best_model = nb_model
    best_model_name = "Naive Bayes"

elif best_accuracy == lr_accuracy:

    best_model = lr_model
    best_model_name = "Logistic Regression"

else:

    best_model = svm_model
    best_model_name = "Support Vector Machine"


print("\nBEST MODEL :", best_model_name)

print(
    "BEST ACCURACY :",
    round(best_accuracy * 100, 2),
    "%"
)


print("\nCLASSIFICATION REPORT \n")

if best_model_name == "Naive Bayes":

    print(
        classification_report(
            y_test,
            nb_predictions
        )
    )

elif best_model_name == "Logistic Regression":

    print(
        classification_report(
            y_test,
            lr_predictions
        )
    )

else:

    print(
        classification_report(
            y_test,
            svm_predictions
        )
    )

if best_model_name == "Naive Bayes":

    cm = confusion_matrix(
        y_test,
        nb_predictions
    )

elif best_model_name == "Logistic Regression":

    cm = confusion_matrix(
        y_test,
        lr_predictions
    )

else:

    cm = confusion_matrix(
        y_test,
        svm_predictions
    )

def predict_message(message):

    # Clean text
    cleaned_message = clean_text(message)

    # Convert to TF-IDF
    vector = vectorizer.transform(
        [cleaned_message]
    )

    # Prediction
    prediction = best_model.predict(vector)

    if prediction[0] == 1:

        return "SPAM MESSAGE"

    else:

        return "HAM MESSAGE"



user_message = input(
    "Enter SMS Message:\n"
)

result = predict_message(user_message)

print("\nPrediction :", result)


