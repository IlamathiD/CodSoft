import pandas as pd
import numpy as np
import re
import string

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

train_data = pd.read_csv(
    "train_data.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    engine="python"
)

print("\nTRAIN DATASET \n")

print(train_data.head())

test_data = pd.read_csv(
    "test_data.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "DESCRIPTION"],
    engine="python"
)

print("\n TEST DATASET\n")

print(test_data.head())

test_solution = pd.read_csv(
    "test_data_solution.txt",
    sep=" ::: ",
    names=["ID", "TITLE", "GENRE", "DESCRIPTION"],
    engine="python"
)

print("\nTEST SOLUTION DATASET\n")

print(test_solution.head())

print("\nNULL VALUES\n")

print(train_data.isnull().sum())

train_data = train_data.dropna()

test_data = test_data.dropna()

test_solution = test_solution.dropna()

def clean_text(text):
    text = text.lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(
        str.maketrans('', '', string.punctuation)
    )

    text = re.sub(r'\s+', ' ', text).strip()

    return text


train_data["CLEAN_DESCRIPTION"] = train_data[
    "DESCRIPTION"
].apply(clean_text)

test_data["CLEAN_DESCRIPTION"] = test_data[
    "DESCRIPTION"
].apply(clean_text)

test_solution["CLEAN_DESCRIPTION"] = test_solution[
    "DESCRIPTION"
].apply(clean_text)


print("\nCLEANED TEXT SAMPLE \n")

print(
    train_data[
        ["DESCRIPTION", "CLEAN_DESCRIPTION"]
    ].head()
)

encoder = LabelEncoder()

y_train = encoder.fit_transform(
    train_data["GENRE"]
)

y_test = encoder.transform(
    test_solution["GENRE"]
)

print("\nGENRE LABELS\n")

for index, genre in enumerate(encoder.classes_):

    print(index, " ---> ", genre)

vectorizer = TfidfVectorizer(
    stop_words='english',
    max_features=5000
)

X_train = vectorizer.fit_transform(
    train_data["CLEAN_DESCRIPTION"]
)

X_test = vectorizer.transform(
    test_data["CLEAN_DESCRIPTION"]
)

print("\nTF-IDF TRAIN SHAPE :", X_train.shape)

print("TF-IDF TEST SHAPE  :", X_test.shape)

#  MULTINOMIAL NAIVE BAYES
print("/n")

print("TRAINING MULTINOMIAL NAIVE BAYES MODEL")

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


#  LOGISTIC REGRESSION
print("/n")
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
print("TRAINING SUPPORT VECTOR MACHINE MODEL")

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

print("\n MODEL COMPARISON \n")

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

print("\n CLASSIFICATION REPORT\n")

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

print("\nGENERATING CONFUSION MATRIX...\n")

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


def predict_movie_genre(movie_plot):
    movie_plot = clean_text(movie_plot)
    vector = vectorizer.transform([movie_plot])
    prediction = best_model.predict(vector)
    genre = encoder.inverse_transform(prediction)

    return genre[0]


print("MOVIE GENRE PREDICTION SYSTEM")

user_input = input(
    "Enter Movie Plot Summary:\n"
)

predicted_genre = predict_movie_genre(
    user_input
)

print("\nPredicted Genre :", predicted_genre)


