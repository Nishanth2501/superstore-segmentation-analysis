import pandas as pd

# Load dataset
data_path = "/Users/nishanthreddypalugula/Projects/superstore-segmentation-analysis/data/superstore_data.csv"  # Update if needed
df = pd.read_csv(data_path)

# Display initial shape and columns
print("Initial dataset shape:", df.shape)
print("Columns in dataset:", df.columns)

# 1. Check for missing values
missing_summary = df.isnull().sum()
print("\nMissing values per column:\n", missing_summary)

# 2. Drop rows with critical missing info (e.g., customer ID)
critical_cols = ["Id"]  # Only checking for customer ID as it's essential
df_cleaned = df.dropna(subset=critical_cols)

# 3. Fill or drop other missing values
# Fill missing income with median
if "Income" in df_cleaned.columns:
    df_cleaned["Income"] = df_cleaned["Income"].fillna(df_cleaned["Income"].median())

# 4. Remove duplicate records
df_cleaned = df_cleaned.drop_duplicates(subset=["Id"])

# 5. Check and fix data types
df_cleaned["Year_Birth"] = pd.to_numeric(df_cleaned["Year_Birth"], errors="coerce")
if "Income" in df_cleaned.columns:
    df_cleaned["Income"] = pd.to_numeric(df_cleaned["Income"], errors="coerce")

# 6. Optional: Drop irrelevant columns
irrelevant_cols = ["Timestamp", "Unnamed: 0"]  # Example, adjust if needed
df_cleaned = df_cleaned.drop(
    columns=[col for col in irrelevant_cols if col in df_cleaned.columns]
)

# 7. Final shape and save cleaned data
print("Cleaned dataset shape:", df_cleaned.shape)
df_cleaned.to_csv("data/superstore-marketing-campaign-cleaned.csv", index=False)
print("Cleaned data saved to 'data/superstore-marketing-campaign-cleaned.csv'")
