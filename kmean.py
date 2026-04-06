from sklearn.datasets import load_iris
from sklearn.cluster import DBSCAN, KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Load and scale Iris data
data = load_iris()
X = StandardScaler().fit_transform(data.data)

# Apply DBSCAN and K-means
db_labels = DBSCAN(eps=0.5, min_samples=5).fit_predict(X)
km_labels = KMeans(n_clusters=3, random_state=42).fit_predict(X)

# Visualize using first two features
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(X[:, 0], X[:, 1], c=db_labels)
plt.title("DBSCAN")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.subplot(1, 2, 2)
plt.scatter(X[:, 0], X[:, 1], c=km_labels)
plt.title("K-means")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()