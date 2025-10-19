import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# Load features for clustering
df = pd.read_csv("data/customer_features_for_clustering.csv")

# 1. Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(df)

# 2. Elbow Method for K-Means
wcss = []
K = range(2, 11)
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(K, wcss, marker="o")
plt.title("Elbow Method For Optimal K")
plt.xlabel("Number of Clusters")
plt.ylabel("Within-Cluster Sum of Squares (WCSS)")
plt.tight_layout()
plt.savefig("visualizations/kmeans_elbow.png")
plt.show()

# 3. Silhouette Score for each K
sil_scores = []
for k in K:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    sil_scores.append(silhouette_score(X, labels))

plt.figure()
plt.plot(K, sil_scores, marker="o")
plt.title("Silhouette Score For KMeans Clustering")
plt.xlabel("Number of Clusters")
plt.ylabel("Silhouette Score")
plt.tight_layout()
plt.savefig("visualizations/kmeans_silhouette.png")
plt.show()

# 4. Pick a value for n_clusters (for example, the point where elbow/silhouette is maximized)
n_clusters = np.argmax(sil_scores) + 2  # +2 since range starts at 2

# Final KMeans clustering
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
df["KMeans_Cluster"] = kmeans.fit_predict(X)
print(f"K-Means optimal clusters: {n_clusters}")

# 5. DBSCAN clustering (tune eps/min_samples for best results)
dbscan = DBSCAN(eps=1.2, min_samples=6)  # You may adjust eps as needed
df["DBSCAN_Cluster"] = dbscan.fit_predict(X)
n_dbscan = len(set(df["DBSCAN_Cluster"])) - (
    1 if -1 in df["DBSCAN_Cluster"].values else 0
)
print(f"DBSCAN found {n_dbscan} clusters (excluding noise, labeled as -1)")

# Save clustering results
df.to_csv("data/customer_segments.csv", index=False)
print(
    "Clustering results saved to 'data/customer_segments.csv'. Elbow and silhouette plots in 'visualizations/'."
)
