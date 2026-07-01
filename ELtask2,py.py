import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

sns.set_style("whitegrid")
df = pd.read_csv(r"C:\Users\hemap\Downloads\Titanic-Dataset.csv")
print(df.head())
print(df.info())
print(df.describe())
print(df.describe(include='all'))
print("Mean Age:", df["Age"].mean())
print("Median Age:", df["Age"].median())
print("Standard Deviation:", df["Age"].std())
df.isnull().sum()
plt.figure(figsize=(8,5))
sns.heatmap(df.isnull(), cbar=False, cmap="viridis")
plt.title("Missing Values")
plt.show()
plt.figure(figsize=(7,5))
sns.histplot(df["Age"], bins=30, kde=True)

plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")

plt.show()
plt.figure(figsize=(7,5))
sns.histplot(df["Fare"], bins=30, kde=True, color="orange")

plt.title("Fare Distribution")

plt.show()
plt.figure(figsize=(6,4))
sns.boxplot(y=df["Age"])

plt.title("Boxplot of Age")

plt.show()
plt.figure(figsize=(6,4))
sns.boxplot(y=df["Fare"], color="green")

plt.title("Boxplot of Fare")

plt.show()
sns.pairplot(df[['Age','Fare','Pclass','Survived']],
             hue='Survived')

plt.show()
plt.figure(figsize=(6,4))

sns.countplot(x="Survived", data=df)

plt.title("Survival Count")

plt.show()
plt.figure(figsize=(6,4))

sns.countplot(x="Sex",
              hue="Survived",
              data=df)

plt.title("Survival by Gender")

plt.show()
plt.figure(figsize=(6,4))

sns.countplot(x="Pclass",
              hue="Survived",
              data=df)

plt.title("Survival by Passenger Class")

plt.show()
fig = px.histogram(
    df,
    x="Age",
    color="Survived",
    title="Interactive Age Distribution"
)

fig.show()
plt.figure(figsize=(7,5))

sns.scatterplot(
    x="Age",
    y="Fare",
    hue="Survived",
    data=df
)

plt.title("Age vs Fare")

plt.show()

# =====================================================
# 4. Identify Patterns, Trends, and Anomalies
# 5. Make Basic Feature-Level Inferences
# =====================================================

# Correlation between numeric features
print("Correlation Matrix:")
print(df.corr(numeric_only=True))

# Survival rate by Gender
print("\nSurvival Rate by Gender:")
print(df.groupby("Sex")["Survived"].mean())

# Survival rate by Passenger Class
print("\nSurvival Rate by Passenger Class:")
print(df.groupby("Pclass")["Survived"].mean())

# Average Age based on Survival
print("\nAverage Age by Survival:")
print(df.groupby("Survived")["Age"].mean())

# Average Fare based on Survival
print("\nAverage Fare by Survival:")
print(df.groupby("Survived")["Fare"].mean())

# Average Fare by Passenger Class
print("\nAverage Fare by Passenger Class:")
print(df.groupby("Pclass")["Fare"].mean())

# Detect Outliers in Fare using IQR
Q1 = df["Fare"].quantile(0.25)
Q3 = df["Fare"].quantile(0.75)
IQR = Q3 - Q1

outliers = df[(df["Fare"] < (Q1 - 1.5 * IQR)) |
              (df["Fare"] > (Q3 + 1.5 * IQR))]

print("\nNumber of Fare Outliers:", len(outliers))

# Survival Percentage by Gender
print("\nSurvival Percentage by Gender:")
print((df.groupby("Sex")["Survived"].mean() * 100).round(2))

# Survival Percentage by Passenger Class
print("\nSurvival Percentage by Passenger Class:")
print((df.groupby("Pclass")["Survived"].mean() * 100).round(2))

# =====================================================
# Basic Inferences
# =====================================================

print("\n===== Basic Feature-Level Inferences =====")

print("- Female passengers have a higher survival rate than male passengers.")
print("- First-class passengers have the highest survival rate.")
print("- Fare contains several outliers.")
print("- Most passengers are adults between 20 and 40 years of age.")
print("- Higher fare passengers generally had better chances of survival.")
print("- Passenger class and gender strongly influence survival.")


