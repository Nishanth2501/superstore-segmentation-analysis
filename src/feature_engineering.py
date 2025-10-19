import pandas as pd
from datetime import datetime

# Load cleaned data
df = pd.read_csv("data/superstore-marketing-campaign-cleaned.csv")

print("=== FEATURE ENGINEERING ===")
print(f"Initial dataset shape: {df.shape}")

# 1. Calculate Age from Year_Birth
current_year = datetime.now().year
df["Age"] = current_year - df["Year_Birth"]

# 2. Calculate Total Spending across all product categories
df["TotalSpending"] = (
    df["MntWines"]
    + df["MntFruits"]
    + df["MntMeatProducts"]
    + df["MntFishProducts"]
    + df["MntSweetProducts"]
    + df["MntGoldProds"]
)

# 3. Calculate Total Purchases across all channels
df["TotalPurchases"] = (
    df["NumWebPurchases"] + df["NumCatalogPurchases"] + df["NumStorePurchases"]
)

# 4. Calculate Average Spending per Purchase
df["AvgSpendingPerPurchase"] = df["TotalSpending"] / (
    df["TotalPurchases"] + 1
)  # +1 to avoid division by zero

# 5. Calculate Total Children in household
df["TotalChildren"] = df["Kidhome"] + df["Teenhome"]

# 6. Customer Tenure (days since becoming a customer)
df["Dt_Customer"] = pd.to_datetime(df["Dt_Customer"])
reference_date = df["Dt_Customer"].max()
df["CustomerTenure"] = (reference_date - df["Dt_Customer"]).dt.days

# 7. Encode categorical variables for clustering
# Education encoding (ordinal)
education_order = {"Basic": 0, "2n Cycle": 1, "Graduation": 2, "Master": 3, "PhD": 4}
df["Education_Encoded"] = df["Education"].map(education_order)

# Marital Status encoding (one-hot style but combined into categories)
marital_mapping = {
    "Single": 0,
    "Together": 1,
    "Married": 1,
    "Divorced": 2,
    "Widow": 2,
    "Alone": 0,
    "Absurd": 0,
    "YOLO": 0,
}
df["Marital_Encoded"] = df["Marital_Status"].map(marital_mapping).fillna(0)

# 8. Select features for clustering
features = [
    "Age",
    "Income",
    "TotalSpending",
    "TotalPurchases",
    "AvgSpendingPerPurchase",
    "TotalChildren",
    "CustomerTenure",
    "Recency",
    "NumWebVisitsMonth",
    "NumDealsPurchases",
    "Education_Encoded",
    "Marital_Encoded",
]

# 9. Create clustering dataset (keep Id for reference)
cluster_df = df[["Id"] + features].dropna()
print(f"\nClustering dataset shape: {cluster_df.shape}")
print(f"Features for clustering: {features}")
print(f"\nFeature summary statistics:")
print(cluster_df[features].describe())

# Save processed data for clustering
cluster_df.to_csv("data/customer_features_for_clustering.csv", index=False)
print("\nEngineered features saved to 'data/customer_features_for_clustering.csv'")

# Also save the full dataset with all engineered features
df.to_csv("data/superstore_data_with_features.csv", index=False)
print("Full dataset with features saved to 'data/superstore_data_with_features.csv'")
