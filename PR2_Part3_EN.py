# ============================================================
# PR2 - PART III: SUPERVISED MACHINE LEARNING
# Neural Network (MLP) + Random Forest + kNN
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import warnings
warnings.filterwarnings('ignore')

# --- 1. Load Data ---
df = pd.read_csv('winequality-red-normalized.csv')

features = ['fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
            'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
            'density', 'pH', 'sulphates', 'alcohol']

X = df[features]
y = df['quality_cat']

# --- 2. Train/Test Split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("=== PART III: SUPERVISED MACHINE LEARNING ===")
print(f"\nTotal data objects: {len(df)}")
print(f"Training set: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
print(f"Test set: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")

print("\nClass distribution in training set:")
for c in sorted(y_train.unique()):
    n = (y_train == c).sum()
    print(f"  Class {c}: {n} ({n/len(y_train)*100:.1f}%)")

print("\nClass distribution in test set:")
for c in sorted(y_test.unique()):
    n = (y_test == c).sum()
    print(f"  Class {c}: {n} ({n/len(y_test)*100:.1f}%)")

# ============================================================
# Helper Function
# ============================================================
def evaluate_model(name, y_true, y_pred):
    print(f"\n{'='*50}")
    print(f"{name} - Results")
    print(f"{'='*50}")
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"\nClassification Report:\n{classification_report(y_true, y_pred, zero_division=0)}")
    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Low', 'Medium', 'High'],
                yticklabels=['Low', 'Medium', 'High'])
    plt.title(f'{name} - Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(f'{name.replace(" ", "_")}_confusion.png', dpi=150)
    plt.show()
    
    return {'Model': name, 'Accuracy': acc, 'Precision': prec,
            'Recall': rec, 'F1-Score': f1}

# ============================================================
# ALGORITHM 1: NEURAL NETWORK (MLP) - MANDATORY
# ============================================================
print("\n" + "="*60)
print("ALGORITHM 1: NEURAL NETWORK (MLPClassifier)")
print("="*60)

print("""
MLP Hyperparameters (available in sklearn / Orange tool):
- hidden_layer_sizes: Number of neurons in each hidden layer.
  Example: (100,) = 1 hidden layer with 100 neurons
  Example: (100,50) = 2 hidden layers with 100 and 50 neurons
- activation: Activation function ('relu', 'tanh', 'logistic', 'identity')
- solver: Optimization algorithm ('adam', 'sgd', 'lbfgs')
- alpha: L2 regularization parameter (prevents overfitting)
- learning_rate: Learning rate schedule ('constant', 'invscaling', 'adaptive')
- max_iter: Maximum number of training iterations
- random_state: Seed for reproducibility

Reason for choosing Neural Network (MLP):
- Required by the assignment (mandatory algorithm)
- Can model complex, non-linear decision boundaries
- Works well with normalized data
- Highly configurable architecture for experimentation
""")

# Experiment 1: Single hidden layer (100 neurons)
print("\n--- Experiment 1: hidden_layers=(100,), activation=relu, solver=adam ---")
mlp1 = MLPClassifier(hidden_layer_sizes=(100,), activation='relu',
                     solver='adam', max_iter=500, random_state=42)
mlp1.fit(X_train, y_train)
mlp1_train_acc = accuracy_score(y_train, mlp1.predict(X_train))
mlp1_test_acc = accuracy_score(y_test, mlp1.predict(X_test))
print(f"Training Accuracy: {mlp1_train_acc:.4f}")
print(f"Test Accuracy: {mlp1_test_acc:.4f}")

# Experiment 2: Two hidden layers (100, 50 neurons)
print("\n--- Experiment 2: hidden_layers=(100,50), activation=relu, solver=adam ---")
mlp2 = MLPClassifier(hidden_layer_sizes=(100, 50), activation='relu',
                     solver='adam', max_iter=500, random_state=42)
mlp2.fit(X_train, y_train)
mlp2_train_acc = accuracy_score(y_train, mlp2.predict(X_train))
mlp2_test_acc = accuracy_score(y_test, mlp2.predict(X_test))
print(f"Training Accuracy: {mlp2_train_acc:.4f}")
print(f"Test Accuracy: {mlp2_test_acc:.4f}")

# Experiment 3: Three hidden layers (128, 64, 32 neurons), tanh activation
print("\n--- Experiment 3: hidden_layers=(128,64,32), activation=tanh, solver=adam ---")
mlp3 = MLPClassifier(hidden_layer_sizes=(128, 64, 32), activation='tanh',
                     solver='adam', max_iter=500, random_state=42)
mlp3.fit(X_train, y_train)
mlp3_train_acc = accuracy_score(y_train, mlp3.predict(X_train))
mlp3_test_acc = accuracy_score(y_test, mlp3.predict(X_test))
print(f"Training Accuracy: {mlp3_train_acc:.4f}")
print(f"Test Accuracy: {mlp3_test_acc:.4f}")

# Select best MLP model based on test accuracy
mlp_models = [('MLP (100)', mlp1, mlp1_test_acc),
              ('MLP (100,50)', mlp2, mlp2_test_acc),
              ('MLP (128,64,32)', mlp3, mlp3_test_acc)]
best_mlp_name, best_mlp, best_mlp_acc = max(mlp_models, key=lambda x: x[2])
print(f"\nBest MLP model: {best_mlp_name} (Test Acc: {best_mlp_acc:.4f})")

# ============================================================
# ALGORITHM 2: RANDOM FOREST
# ============================================================
print("\n" + "="*60)
print("ALGORITHM 2: RANDOM FOREST")
print("="*60)

print("""
Random Forest Hyperparameters (available in sklearn / Orange tool):
- n_estimators: Number of trees in the forest.
- max_depth: Maximum depth of each tree (None = unlimited).
- min_samples_split: Minimum number of samples required to split a node.
- min_samples_leaf: Minimum number of samples required at a leaf node.
- criterion: Function to measure the quality of a split ('gini', 'entropy').

Reason for choosing Random Forest:
- Ensemble method that is resistant to overfitting
- Provides feature importance ranking
- Handles both linear and non-linear relationships
- Works well with both normalized and unnormalized data
- Good baseline for comparison with neural networks
""")

# Experiment 1: 100 trees, unlimited depth
print("\n--- Experiment 1: n_estimators=100, max_depth=None, criterion=gini ---")
rf1 = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
rf1.fit(X_train, y_train)
rf1_train_acc = accuracy_score(y_train, rf1.predict(X_train))
rf1_test_acc = accuracy_score(y_test, rf1.predict(X_test))
print(f"Training Accuracy: {rf1_train_acc:.4f}")
print(f"Test Accuracy: {rf1_test_acc:.4f}")

# Experiment 2: 200 trees, max_depth=10
print("\n--- Experiment 2: n_estimators=200, max_depth=10, criterion=gini ---")
rf2 = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
rf2.fit(X_train, y_train)
rf2_train_acc = accuracy_score(y_train, rf2.predict(X_train))
rf2_test_acc = accuracy_score(y_test, rf2.predict(X_test))
print(f"Training Accuracy: {rf2_train_acc:.4f}")
print(f"Test Accuracy: {rf2_test_acc:.4f}")

# Experiment 3: 150 trees, max_depth=15, entropy criterion
print("\n--- Experiment 3: n_estimators=150, max_depth=15, criterion=entropy ---")
rf3 = RandomForestClassifier(n_estimators=150, max_depth=15,
                             criterion='entropy', random_state=42)
rf3.fit(X_train, y_train)
rf3_train_acc = accuracy_score(y_train, rf3.predict(X_train))
rf3_test_acc = accuracy_score(y_test, rf3.predict(X_test))
print(f"Training Accuracy: {rf3_train_acc:.4f}")
print(f"Test Accuracy: {rf3_test_acc:.4f}")

# Select best RF model
rf_models = [('RF (100, None)', rf1, rf1_test_acc),
             ('RF (200, d=10)', rf2, rf2_test_acc),
             ('RF (150, d=15, entropy)', rf3, rf3_test_acc)]
best_rf_name, best_rf, best_rf_acc = max(rf_models, key=lambda x: x[2])
print(f"\nBest RF model: {best_rf_name} (Test Acc: {best_rf_acc:.4f})")

# ============================================================
# ALGORITHM 3: k-NEAREST NEIGHBORS (kNN)
# ============================================================
print("\n" + "="*60)
print("ALGORITHM 3: k-NEAREST NEIGHBORS (kNN)")
print("="*60)

print("""
kNN Hyperparameters (available in sklearn / Orange tool):
- n_neighbors (k): Number of neighbors to consider for voting.
- weights: Weight function used in prediction.
  - 'uniform': All neighbors are weighted equally.
  - 'distance': Closer neighbors have more influence.
- metric: Distance metric ('euclidean', 'manhattan', 'minkowski').
- p: Parameter for Minkowski metric (p=1: Manhattan, p=2: Euclidean).

Reason for choosing kNN:
- Simple, intuitive instance-based algorithm
- No explicit training phase (lazy learner)
- Works very well with normalized data (all features on same scale)
- Easy to experiment with k and distance metrics
- Different paradigm than MLP and RF, providing diverse comparison
""")

# Experiment 1: k=5, uniform weights
print("\n--- Experiment 1: k=5, weights=uniform, metric=euclidean ---")
knn1 = KNeighborsClassifier(n_neighbors=5, weights='uniform')
knn1.fit(X_train, y_train)
knn1_train_acc = accuracy_score(y_train, knn1.predict(X_train))
knn1_test_acc = accuracy_score(y_test, knn1.predict(X_test))
print(f"Training Accuracy: {knn1_train_acc:.4f}")
print(f"Test Accuracy: {knn1_test_acc:.4f}")

# Experiment 2: k=7, distance weights
print("\n--- Experiment 2: k=7, weights=distance, metric=euclidean ---")
knn2 = KNeighborsClassifier(n_neighbors=7, weights='distance')
knn2.fit(X_train, y_train)
knn2_train_acc = accuracy_score(y_train, knn2.predict(X_train))
knn2_test_acc = accuracy_score(y_test, knn2.predict(X_test))
print(f"Training Accuracy: {knn2_train_acc:.4f}")
print(f"Test Accuracy: {knn2_test_acc:.4f}")

# Experiment 3: k=11, distance weights, manhattan metric
print("\n--- Experiment 3: k=11, weights=distance, metric=manhattan ---")
knn3 = KNeighborsClassifier(n_neighbors=11, weights='distance', metric='manhattan')
knn3.fit(X_train, y_train)
knn3_train_acc = accuracy_score(y_train, knn3.predict(X_train))
knn3_test_acc = accuracy_score(y_test, knn3.predict(X_test))
print(f"Training Accuracy: {knn3_train_acc:.4f}")
print(f"Test Accuracy: {knn3_test_acc:.4f}")

# Select best kNN model
knn_models = [('kNN (k=5, uniform)', knn1, knn1_test_acc),
              ('kNN (k=7, dist)', knn2, knn2_test_acc),
              ('kNN (k=11, dist, manh)', knn3, knn3_test_acc)]
best_knn_name, best_knn, best_knn_acc = max(knn_models, key=lambda x: x[2])
print(f"\nBest kNN model: {best_knn_name} (Test Acc: {best_knn_acc:.4f})")

# ============================================================
# TEST SET EVALUATION (Best Model from Each Algorithm)
# ============================================================
print("\n" + "="*60)
print("TEST SET EVALUATION (Best Models)")
print("="*60)

results = []
results.append(evaluate_model(best_mlp_name, y_test, best_mlp.predict(X_test)))
results.append(evaluate_model(best_rf_name, y_test, best_rf.predict(X_test)))
results.append(evaluate_model(best_knn_name, y_test, best_knn.predict(X_test)))

# --- Comparison Table ---
print("\n" + "="*60)
print("MODEL COMPARISON TABLE")
print("="*60)
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Comparison chart
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
x = np.arange(len(metrics))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
for i, row in results_df.iterrows():
    values = [row[m] for m in metrics]
    ax.bar(x + i*width, values, width, label=row['Model'])

ax.set_xlabel('Metric')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison (Test Set)')
ax.set_xticks(x + width)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=150)
plt.show()

# --- Feature Importance (Random Forest) ---
if best_rf is not None:
    importances = best_rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\nRandom Forest - Feature Importance Ranking:")
    for i, idx in enumerate(indices):
        print(f"  {i+1}. {features[idx]}: {importances[idx]:.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.bar(range(len(features)), importances[indices])
    plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, ha='right')
    plt.title('Random Forest - Feature Importance')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=150)
    plt.show()

# --- Final Conclusions ---
print("\n=== PART III CONCLUSIONS ===")
print("1. All three algorithms were trained and tested on the Wine Quality dataset.")
print("2. Each algorithm was run with 3 different hyperparameter configurations.")
print("3. The best model from each algorithm was selected based on test accuracy.")
print("4. Neural Network, Random Forest, and kNN provide complementary perspectives:")
print("   - MLP captures complex non-linear patterns")
print("   - Random Forest provides feature importance and is robust to overfitting")
print("   - kNN is simple, intuitive, and effective with normalized data")
print("5. The moderate accuracy scores reflect the inherent difficulty of the classification task,")
print("   as the wine quality classes overlap significantly in feature space.")
