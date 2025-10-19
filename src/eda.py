import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Set visual style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (8, 6)

# Load cleaned dataset
df = pd.read_csv("data/superstore-marketing-campaign-cleaned.csv")

print("=== EXPLORATORY DATA ANALYSIS ===")
print(f"Dataset shape: {df.shape}")
print("Columns:", list(df.columns))

# Calculate Age from Year_Birth
from datetime import datetime

current_year = datetime.now().year
df["Age"] = current_year - df["Year_Birth"]

# Calculate Total Spending
df["TotalSpending"] = (
    df["MntWines"]
    + df["MntFruits"]
    + df["MntMeatProducts"]
    + df["MntFishProducts"]
    + df["MntSweetProducts"]
    + df["MntGoldProds"]
)

# Numeric summary
print("\nDescriptive statistics for numeric features:")
print(df.describe())

# 1. Distribution plots (histograms) for main numeric variables
num_cols = ["Age", "Income", "TotalSpending"]
for col in num_cols:
    if col in df.columns:
        plt.figure()
        sns.histplot(df[col], kde=True, bins=25)
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(f"visualizations/{col}_histogram.png")

# 2. Boxplots for spending by demographic segments
plt.figure()
sns.boxplot(x="Education", y="TotalSpending", data=df)
plt.title("Total Spending by Education Level")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/spending_by_education.png")

plt.figure()
sns.boxplot(x="Marital_Status", y="TotalSpending", data=df)
plt.title("Total Spending by Marital Status")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("visualizations/spending_by_marital_status.png")

plt.figure()
sns.boxplot(y="Age", data=df)
plt.title("Boxplot of Age")
plt.tight_layout()
plt.savefig("visualizations/age_boxplot.png")

# 3. Correlation matrix
corr = df.select_dtypes(include="number").corr()
print("\nCorrelation matrix:\n", corr)

plt.figure(figsize=(8, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", square=True)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("visualizations/correlation_heatmap.png")

# 4. Pairplot for key numeric variables
sns.pairplot(df[num_cols].dropna(), diag_kind="kde")
plt.tight_layout()
plt.savefig("visualizations/pairplot_numeric.png")

print("EDA figures saved in 'visualizations/' folder.")
