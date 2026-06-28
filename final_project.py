# Thiranex Final Internship Project
# Retail Sales Analysis and Prediction

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


# -------------------------------
# 1. LOAD DATASET
# -------------------------------

df = pd.read_csv("retail_sales.csv")

print("FIRST 5 ROWS")
print(df.head())


print("\nDATASET INFORMATION")
print(df.info())


print("\nMISSING VALUES")
print(df.isnull().sum())



# -------------------------------
# 2. DATA CLEANING
# -------------------------------

print("\nRemoving duplicates...")

df.drop_duplicates(inplace=True)


print("Removing missing values...")

df.dropna(inplace=True)


print("\nAfter Cleaning")
print(df.info())



# -------------------------------
# 3. DATA ANALYSIS
# -------------------------------

print("\nTotal Sales:")

print(df["Sales"].sum())


print("\nAverage Sales:")

print(df["Sales"].mean())



print("\nStatistical Summary")

print(df.describe())



# -------------------------------
# 4. VISUALIZATION
# -------------------------------


# Sales Distribution

plt.figure(figsize=(8,5))

sns.histplot(df["Sales"])

plt.title("Sales Distribution")

plt.xlabel("Sales")

plt.ylabel("Count")

plt.show()



# Category Sales

if "Category" in df.columns:

    plt.figure(figsize=(8,5))

    sns.barplot(
        x="Category",
        y="Sales",
        data=df
    )

    plt.title("Sales by Category")

    plt.show()



# Sales vs Profit

if "Profit" in df.columns:

    plt.figure(figsize=(8,5))

    sns.scatterplot(
        x="Sales",
        y="Profit",
        data=df
    )

    plt.title("Sales vs Profit")

    plt.show()



# -------------------------------
# 5. MACHINE LEARNING MODEL
# -------------------------------


if "Profit" in df.columns:


    X = df[["Sales"]]

    y = df["Profit"]


    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )


    model = LinearRegression()


    model.fit(
        X_train,
        y_train
    )


    prediction = model.predict(
        X_test
    )


    error = mean_absolute_error(
        y_test,
        prediction
    )


    print("\nPrediction Error:")

    print(error)


    print("\nModel Accuracy Completed")



# -------------------------------
# 6. SAVE CLEAN DATA
# -------------------------------


df.to_csv(
    "cleaned_retail_data.csv",
    index=False
)


print("\nCleaned Dataset Saved Successfully")


print("\nPROJECT COMPLETED")