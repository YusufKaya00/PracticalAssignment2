# ============================================================
# PR2 - PART I: DATA PRE-PROCESSING AND EXPLORATION
# Wine Quality Dataset (Red Wine)
# ============================================================

# --- 1. Import Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler
import scipy.stats as stats

# --- 2. Load the Dataset ---
# Upload the winequality-red.csv file to Google Colab first
# Option A: Upload manually
# from google.colab import files
# uploaded = files.upload()

# Option B: If using Google Drive
# from google.colab import drive
# drive.mount('/content/gdrive')
# df = pd.read_csv('/content/gdrive/MyDrive/winequality-red.csv')

df = pd.read_csv('winequality-red.csv')

print("=== DATASET INFORMATION ===")
print(f"Number of data objects: {df.shape[0]}")
print(f"Number of features: {df.shape[1]}")
print("\nData Types:")
print(df.dtypes)

# --- 3. Data Snippet ---
print("\n=== FIRST 10 ROWS (DATA SNIPPET) ===")
print(df.head(10))

# --- 4. Target Variable Categorization ---
# The quality column (values 3-8) is converted to 3 categories for classification
def categorize_quality(q):
    if q <= 5:
        return 0  # Low
    elif q == 6:
        return 1  # Medium
    else:
        return 2  # High

df['quality_cat'] = df['quality'].apply(categorize_quality)

quality_labels = {0: 'Low (<=5)', 1: 'Medium (6)', 2: 'High (>=7)'}

print("\n=== CLASS DISTRIBUTION ===")
print("Number of classes: 3")
print("Class labels: Low (quality<=5), Medium (quality=6), High (quality>=7)")
for cat, label in quality_labels.items():
    count = (df['quality_cat'] == cat).sum()
    pct = count / len(df) * 100
    print(f"  {label}: {count} objects ({pct:.1f}%)")

# --- 5. Missing Values Check ---
print("\n=== MISSING VALUES CHECK ===")
missing = df.isnull().sum()
print(missing)
print(f"\nTotal missing values: {missing.sum()}")

if missing.sum() > 0:
    for col in df.columns:
        if df[col].isnull().sum() > 0:
            df[col].fillna(df[col].mean(), inplace=True)
    print("Solution: Missing values were filled with the mean of each feature.")
else:
    print("No missing values found in the dataset.")

# --- 6. Duplicate Data Objects Check ---
print("\n=== DUPLICATE DATA OBJECTS CHECK ===")
duplicates = df.duplicated().sum()
print(f"Number of duplicate rows: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print(f"Solution: Duplicate rows were removed. New row count: {len(df)}")
else:
    print("No duplicate data objects found.")

# --- 7. Statistical Indicators (Central Tendency and Dispersion) ---
print("\n=== STATISTICAL INDICATORS ===")
features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
            'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
            'density', 'pH', 'sulphates', 'alcohol']

stats_df = df[features].describe()
print(stats_df)

print("\n--- Central Tendency (Mean and Median) ---")
for col in features:
    print(f"  {col}: mean={df[col].mean():.4f}, median={df[col].median():.4f}, std={df[col].std():.4f}")

# --- 8. Outlier Detection (IQR Method) ---
print("\n=== OUTLIER DETECTION (IQR METHOD) ===")
for col in features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = ((df[col] < lower) | (df[col] > upper)).sum()
    print(f"  {col}: {outliers} outliers")

# Handling outliers using capping method
for col in features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    df[col] = df[col].clip(lower=lower, upper=upper)

print("Solution: Outliers were handled using IQR capping method.")

# --- 9. Correlated Features Analysis ---
print("\n=== CORRELATED FEATURES ANALYSIS ===")
corr_matrix = df[features].corr()
plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.5)
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=150)
plt.show()

print("\nHighly correlated feature pairs (|r| > 0.6):")
for i in range(len(features)):
    for j in range(i+1, len(features)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.6:
            print(f"  {features[i]} - {features[j]}: r = {r:.3f}")
print("Solution: Correlated features are noted but kept, as tree-based and neural network models can handle them.")

# --- 10. Scatter Plots (Class Separability) ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

scatter1 = axes[0].scatter(df['alcohol'], df['volatile acidity'],
                           c=df['quality_cat'], cmap='viridis', alpha=0.6, s=20)
axes[0].set_xlabel('Alcohol')
axes[0].set_ylabel('Volatile Acidity')
axes[0].set_title('Scatter Plot 1: Alcohol vs Volatile Acidity')
plt.colorbar(scatter1, ax=axes[0], label='Quality Category')

scatter2 = axes[1].scatter(df['citric acid'], df['sulphates'],
                           c=df['quality_cat'], cmap='viridis', alpha=0.6, s=20)
axes[1].set_xlabel('Citric Acid')
axes[1].set_ylabel('Sulphates')
axes[1].set_title('Scatter Plot 2: Citric Acid vs Sulphates')
plt.colorbar(scatter2, ax=axes[1], label='Quality Category')

plt.tight_layout()
plt.savefig('scatter_plots.png', dpi=150)
plt.show()

# --- 11. Histograms (Bar Plots) ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

for cat in sorted(df['quality_cat'].unique()):
    subset = df[df['quality_cat'] == cat]
    axes[0].hist(subset['alcohol'], bins=20, alpha=0.5, label=quality_labels[cat])
axes[0].set_xlabel('Alcohol')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Histogram 1: Alcohol Distribution by Class')
axes[0].legend()

for cat in sorted(df['quality_cat'].unique()):
    subset = df[df['quality_cat'] == cat]
    axes[1].hist(subset['volatile acidity'], bins=20, alpha=0.5, label=quality_labels[cat])
axes[1].set_xlabel('Volatile Acidity')
axes[1].set_ylabel('Frequency')
axes[1].set_title('Histogram 2: Volatile Acidity Distribution by Class')
axes[1].legend()

plt.tight_layout()
plt.savefig('histograms.png', dpi=150)
plt.show()

# --- 12. Distribution Plots (Box Plot and Violin Plot) ---
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

sns.boxplot(x='quality_cat', y='alcohol', data=df, ax=axes[0, 0])
axes[0, 0].set_xticklabels([quality_labels[i] for i in sorted(df['quality_cat'].unique())])
axes[0, 0].set_title('Box Plot: Alcohol Distribution')

sns.violinplot(x='quality_cat', y='alcohol', data=df, ax=axes[0, 1])
axes[0, 1].set_xticklabels([quality_labels[i] for i in sorted(df['quality_cat'].unique())])
axes[0, 1].set_title('Violin Plot: Alcohol Distribution')

sns.boxplot(x='quality_cat', y='volatile acidity', data=df, ax=axes[1, 0])
axes[1, 0].set_xticklabels([quality_labels[i] for i in sorted(df['quality_cat'].unique())])
axes[1, 0].set_title('Box Plot: Volatile Acidity Distribution')

sns.violinplot(x='quality_cat', y='volatile acidity', data=df, ax=axes[1, 1])
axes[1, 1].set_xticklabels([quality_labels[i] for i in sorted(df['quality_cat'].unique())])
axes[1, 1].set_title('Violin Plot: Volatile Acidity Distribution')

plt.tight_layout()
plt.savefig('distributions.png', dpi=150)
plt.show()

# --- 13. Data Normalization ---
print("\n=== DATA NORMALIZATION ===")
print("Normalization is necessary because features have very different scales.")
print("For example, 'total sulfur dioxide' ranges from 6-289, while 'density' ranges from 0.99-1.00.")
print("Distance-based algorithms (kNN, K-Means) and neural networks benefit from normalized data.")

print("\nRanges before normalization:")
for col in features:
    print(f"  {col}: [{df[col].min():.4f}, {df[col].max():.4f}]")

scaler = MinMaxScaler()
df_normalized = df.copy()
df_normalized[features] = scaler.fit_transform(df[features])

print("\nRanges after normalization (Min-Max scaling to [0,1]):")
for col in features:
    print(f"  {col}: [{df_normalized[col].min():.4f}, {df_normalized[col].max():.4f}]")

print("\nNormalized data (first 5 rows):")
print(df_normalized.head())

df_normalized.to_csv('winequality-red-normalized.csv', index=False)
print("\nNormalized data saved as 'winequality-red-normalized.csv'")

# --- 14. Part I Conclusions ---
print("\n=== PART I CONCLUSIONS ===")
print("1. Class Balance: The classes are imbalanced - the Low class dominates the dataset.")
print("2. Visual Representation: Scatter plots show partial class separability, especially using alcohol and volatile acidity.")
print("3. Data Groupings: 2-3 groupings can be identified, but they overlap significantly.")
print("4. Grouping Proximity: The identified groupings are close to each other, making classification challenging.")
print("5. Statistical Indicators: Higher quality wines tend to have higher alcohol content and lower volatile acidity.")
print("6. Features selected for further analysis: All 11 features will be used.")
