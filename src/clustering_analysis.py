import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load clustering results
df = pd.read_csv("data/customer_segments.csv")

# 1. Descriptive Stats By Cluster (KMeans)
cluster_col = "KMeans_Cluster"
features = [
    col
    for col in df.columns
    if col not in ["CustomerID", cluster_col, "DBSCAN_Cluster"]
]

summary = df.groupby(cluster_col)[features].mean()
print("Mean feature values by KMeans cluster:")
print(summary)

# Save summary as CSV for reporting
summary.to_csv("report/cluster_summary.csv")
print("Cluster feature summary saved to 'report/cluster_summary.csv'.")

# 2. Counts per cluster
cluster_counts = df[cluster_col].value_counts().sort_index()
print("Cluster sizes:\n", cluster_counts)

# 3. Visualize clusters using first two features (e.g., Age vs TotalPurchase)
feat_x = features[0] if features else "Age"
feat_y = features[1] if len(features) > 1 else "TotalPurchase"
plt.figure(figsize=(8, 6))
sns.scatterplot(
    data=df, x=feat_x, y=feat_y, hue=cluster_col, palette="tab10", alpha=0.7
)
plt.title(f"Customer Segments: {feat_x} vs {feat_y} colored by Cluster")
plt.tight_layout()
plt.savefig("visualizations/cluster_scatterplot.png")
plt.show()

# 4. Boxplots/Metrics by cluster
for feature in features:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=cluster_col, y=feature, data=df)
    plt.title(f"Distribution of {feature} by Cluster")
    plt.tight_layout()
    plt.savefig(f"visualizations/boxplot_{feature}_by_cluster.png")
    plt.close()

print("Cluster profile visuals saved in visualizations/.")

# Optional: t-SNE visualization for more advanced view
try:
    from sklearn.manifold import TSNE

    X = df[features].values
    tsne = TSNE(n_components=2, random_state=42, perplexity=40)
    X_embedded = tsne.fit_transform(X)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=X_embedded[:, 0],
        y=X_embedded[:, 1],
        hue=df[cluster_col],
        palette="tab10",
        alpha=0.8,
    )
    plt.title("t-SNE visualization of clusters")
    plt.tight_layout()
    plt.savefig("visualizations/tsne_clusters.png")
    plt.show()
except Exception as e:
    print("t-SNE plot skipped (install scikit-learn v1.2+ if needed).")
