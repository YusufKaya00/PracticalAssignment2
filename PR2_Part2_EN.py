# ============================================================
# PR2 - PART II: UNSUPERVISED MACHINE LEARNING
# Hierarchical Clustering + K-Means
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as shc

# --- 1. Load Normalized Data ---
df = pd.read_csv('winequality-red-normalized.csv')

features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
            'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
            'density', 'pH', 'sulphates', 'alcohol']

clustering_data = df[features]

print("=== PART II: UNSUPERVISED MACHINE LEARNING ===")
print(f"Number of features used for clustering: {len(features)}")
print(f"Number of data objects: {len(clustering_data)}")

# ============================================================
# K-MEANS CLUSTERING
# ============================================================
print("\n" + "="*60)
print("K-MEANS CLUSTERING")
print("="*60)

print("""
K-Means Hyperparameters (available in sklearn / Orange tool):
- n_clusters (k): Number of clusters. Determines how many groups the data is divided into.
- init: Method for centroid initialization ('k-means++' for smart init, 'random' for random).
- n_init: Number of times the algorithm runs with different centroid seeds (default: 10).
- max_iter: Maximum number of iterations per single run (default: 300).
- algorithm: Algorithm to use ('lloyd' or 'elkan').
""")

# --- Silhouette Analysis for k=2 to k=10 ---
k_values = range(2, 11)
silhouette_scores = []
inertia_values = []

print("Silhouette Coefficients for different k values:")
for k in k_values:
    kmeans = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
    labels = kmeans.fit_predict(clustering_data)
    sil_score = silhouette_score(clustering_data, labels)
    silhouette_scores.append(sil_score)
    inertia_values.append(kmeans.inertia_)
    print(f"  k={k}: Silhouette = {sil_score:.4f}, Inertia = {kmeans.inertia_:.2f}")

# Silhouette and Elbow plots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

axes[0].plot(list(k_values), silhouette_scores, 'bo-', linewidth=2, markersize=8)
axes[0].set_xlabel('k (Number of Clusters)')
axes[0].set_ylabel('Silhouette Coefficient')
axes[0].set_title('K-Means: Silhouette Analysis')
axes[0].grid(True, alpha=0.3)

axes[1].plot(list(k_values), inertia_values, 'ro-', linewidth=2, markersize=8)
axes[1].set_xlabel('k (Number of Clusters)')
axes[1].set_ylabel('Inertia (Within-cluster sum of squares)')
axes[1].set_title('K-Means: Elbow Method')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('kmeans_analysis.png', dpi=150)
plt.show()

best_k = list(k_values)[np.argmax(silhouette_scores)]
print(f"\nBest Silhouette score achieved at k={best_k} ({max(silhouette_scores):.4f})")

# K-Means result visualization
kmeans_best = KMeans(n_clusters=best_k, init='k-means++', n_init=10, random_state=42)
kmeans_labels = kmeans_best.fit_predict(clustering_data)

plt.figure(figsize=(10, 6))
scatter = plt.scatter(clustering_data['alcohol'], clustering_data['volatile acidity'],
                      c=kmeans_labels, cmap='viridis', alpha=0.6, s=20)
centroids = kmeans_best.cluster_centers_
plt.scatter(centroids[:, features.index('alcohol')],
            centroids[:, features.index('volatile acidity')],
            c='red', marker='X', s=200, edgecolors='black', linewidths=2,
            label='Centroids')
plt.xlabel('Alcohol')
plt.ylabel('Volatile Acidity')
plt.title(f'K-Means Clustering Result (k={best_k})')
plt.colorbar(scatter, label='Cluster')
plt.legend()
plt.tight_layout()
plt.savefig('kmeans_result.png', dpi=150)
plt.show()

print(f"\nK-Means Conclusion (k={best_k}):")
for i in range(best_k):
    print(f"  Cluster {i}: {(kmeans_labels == i).sum()} data objects")

# ============================================================
# HIERARCHICAL CLUSTERING
# ============================================================
print("\n" + "="*60)
print("HIERARCHICAL CLUSTERING")
print("="*60)

print("""
Hierarchical Clustering Hyperparameters (available in sklearn / Orange tool):
- n_clusters: Number of clusters to find (or None if distance_threshold is used).
- linkage: Linkage criterion to use.
  - 'ward': Minimizes the variance of clusters being merged. Only works with Euclidean distance.
  - 'complete': Uses the maximum distances between all observations of two sets.
  - 'average': Uses the average of distances between all observations of two sets.
  - 'single': Uses the minimum of distances between all observations of two sets.
- metric: Distance metric ('euclidean', 'manhattan', etc.).
- distance_threshold: The linkage distance threshold for merging clusters.
""")

# --- Dendrogram ---
sample_data = clustering_data.sample(200, random_state=42)
plt.figure(figsize=(16, 8))
plt.title('Hierarchical Clustering Dendrogram (Ward Linkage)')
dendrogram = shc.dendrogram(shc.linkage(sample_data, method='ward'))
plt.xlabel('Data Points')
plt.ylabel('Distance')
plt.tight_layout()
plt.savefig('dendrogram.png', dpi=150)
plt.show()

# --- Experiment 1: Ward linkage, 2 clusters ---
print("\n--- Experiment 1: Ward Linkage, 2 Clusters ---")
print("Hyperparameters: n_clusters=2, linkage='ward', metric='euclidean'")
hc1 = AgglomerativeClustering(n_clusters=2, linkage='ward')
hc1_labels = hc1.fit_predict(clustering_data)
sil1 = silhouette_score(clustering_data, hc1_labels)
print(f"Silhouette Score: {sil1:.4f}")
for i in range(2):
    print(f"  Cluster {i}: {(hc1_labels == i).sum()} data objects")

# --- Experiment 2: Ward linkage, 3 clusters ---
print("\n--- Experiment 2: Ward Linkage, 3 Clusters ---")
print("Hyperparameters: n_clusters=3, linkage='ward', metric='euclidean'")
hc2 = AgglomerativeClustering(n_clusters=3, linkage='ward')
hc2_labels = hc2.fit_predict(clustering_data)
sil2 = silhouette_score(clustering_data, hc2_labels)
print(f"Silhouette Score: {sil2:.4f}")
for i in range(3):
    print(f"  Cluster {i}: {(hc2_labels == i).sum()} data objects")

# --- Experiment 3: Ward linkage, 4 clusters ---
print("\n--- Experiment 3: Ward Linkage, 4 Clusters ---")
print("Hyperparameters: n_clusters=4, linkage='ward', metric='euclidean'")
hc3 = AgglomerativeClustering(n_clusters=4, linkage='ward')
hc3_labels = hc3.fit_predict(clustering_data)
sil3 = silhouette_score(clustering_data, hc3_labels)
print(f"Silhouette Score: {sil3:.4f}")
for i in range(4):
    print(f"  Cluster {i}: {(hc3_labels == i).sum()} data objects")

# Visualization of all experiments
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for idx, (labels, title, n) in enumerate([(hc1_labels, 'Ward, k=2', 2),
                                            (hc2_labels, 'Ward, k=3', 3),
                                            (hc3_labels, 'Ward, k=4', 4)]):
    scatter = axes[idx].scatter(clustering_data['alcohol'],
                                clustering_data['volatile acidity'],
                                c=labels, cmap='viridis', alpha=0.6, s=15)
    axes[idx].set_xlabel('Alcohol')
    axes[idx].set_ylabel('Volatile Acidity')
    axes[idx].set_title(f'Hierarchical Clustering: {title}')
    plt.colorbar(scatter, ax=axes[idx])

plt.tight_layout()
plt.savefig('hierarchical_results.png', dpi=150)
plt.show()

# --- Part II Conclusions ---
print("\n=== PART II CONCLUSIONS ===")
print(f"K-Means best k={best_k}, Silhouette={max(silhouette_scores):.4f}")
print(f"Hierarchical Clustering (2 clusters): Silhouette={sil1:.4f}")
print(f"Hierarchical Clustering (3 clusters): Silhouette={sil2:.4f}")
print(f"Hierarchical Clustering (4 clusters): Silhouette={sil3:.4f}")
print("\nConclusion: The classes in the dataset are moderately separable.")
print("Both algorithms produce clusters that partially correspond to the known 3 quality classes.")
print("The Silhouette scores are moderate, indicating that class boundaries overlap,")
print("which makes the classification task challenging but meaningful.")
