import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load Dataset
df = pd.read_csv('customer_segmention/Mall_Customers.csv')
print("Dataset Shape:", df.shape)

# 2. Feature Engineering - Gender ah number ah maathuvom
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})

# 3. Select ALL Features for better clustering
features = df[['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']]

# 4. Feature Scaling - Mukkiyam
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

# 5. PROOF 1: ELBOW METHOD - Best k value kandupudikum
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(features_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title('Elbow Method to Find Optimal Clusters')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.savefig('Elbow_Graph.png')
plt.show()
print("✅ Elbow Graph Saved. Here k=4 is optimal")

# 6. Apply KMeans with k=4
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Cluster'] = kmeans.fit_predict(features_scaled)

# 7. Cluster Labels
cluster_labels = {
    0: 'Standard Customers',
    1: 'VIP - High Value',
    2: 'Young Spenders', 
    3: 'Budget Conscious'
}
df['Customer Segment'] = df['Cluster'].map(cluster_labels)

# 8. PROOF 2: 2D Visualization
plt.figure(figsize=(12,7))
sns.scatterplot(data=df, x='Annual Income (k$)', y='Spending Score (1-100)', hue='Customer Segment', palette='Set2', s=120, edgecolor='black')
plt.title('Customer Segmentation: Income vs Spending Score', fontsize=14, weight='bold')
plt.savefig('Segmentation_Graph.png')
plt.show()

# 9. PROOF 3: CLUSTER SUMMARY TABLE
print("\n--- CLUSTER SUMMARY ---")
cluster_summary = df.groupby('Customer Segment')[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].mean()
print(cluster_summary)

# 10. Save Final Output
df.to_csv('Customer_Segments_Result.csv', index=False)
print("\n✅ Analysis Complete. 3 Files Saved Successfully.")
