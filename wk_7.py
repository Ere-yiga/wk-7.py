# Task 1: Load and Explore the Dataset

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

try:
    df = pd.read_csv("your_dataset.csv")
    print("Dataset loaded successfully from CSV!")
except FileNotFoundError:
    print("CSV not found. Loading Iris dataset instead...")
    iris = load_iris(as_frame=True)
    df = iris.frame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))

print("\nFirst 5 rows of the dataset:")
print(df.head())

print("\nDataset Info:")
df.info()

print("\nMissing values per column:")
print(df.isnull().sum())

df = df.fillna(df.mean(numeric_only=True))

# Task 2: Basic Data Analysis
print("\nStatistical Summary:")
print(df.describe())

if 'species' in df.columns and 'sepal length (cm)' in df.columns:
    group_mean = df.groupby('species')['sepal length (cm)'].mean()
    print("\nMean Sepal Length per Species:")
    print(group_mean)

# Task 3: Data Visualization

# 1. Line Chart 
if 'sepal length (cm)' in df.columns:
    plt.figure(figsize=(8,5))
    plt.plot(df.index, df['sepal length (cm)'].cumsum(), marker='o')
    plt.title("Cumulative Sepal Length Trend")
    plt.xlabel("Index")
    plt.ylabel("Cumulative Sepal Length")
    plt.grid(True)
    plt.show()

# 2. Bar Chart
if 'species' in df.columns and 'petal length (cm)' in df.columns:
    plt.figure(figsize=(8,5))
    sns.barplot(x='species', y='petal length (cm)', data=df, estimator='mean')
    plt.title("Average Petal Length per Species")
    plt.xlabel("Species")
    plt.ylabel("Average Petal Length (cm)")
    plt.show()

# 3. Histogram
if 'sepal length (cm)' in df.columns:
    plt.figure(figsize=(8,5))
    plt.hist(df['sepal length (cm)'], bins=20, color='skyblue', edgecolor='black')
    plt.title("Distribution of Sepal Length")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Frequency")
    plt.show()

# 4. Scatter Plot
if 'sepal length (cm)' in df.columns and 'petal length (cm)' in df.columns:
    plt.figure(figsize=(8,5))
    plt.scatter(df['sepal length (cm)'], df['petal length (cm)'], alpha=0.7, c='green')
    plt.title("Sepal Length vs Petal Length")
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.show()

# Observations
print("\nObservations:")
print("- The dataset was cleaned for missing values (if any).")
print("- Statistical analysis showed central tendency & spread of numerical data.")
print("- Grouped analysis revealed category-based differences (e.g., mean sepal length by species).")
print("- Visualizations gave insights into distribution, trends, and relationships.")
