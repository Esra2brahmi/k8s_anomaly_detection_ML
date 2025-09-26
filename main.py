import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier

# -----------------------------
# Step 1: Load dataset
# -----------------------------
df = pd.read_csv("data/k8s_ready_dataset.csv")

X = df.drop(columns=["timestamp", "k8s_label"])
y = df["k8s_label"]

categorical_features = ["namespace", "pod_id"]
numeric_features = [col for col in X.columns if col not in categorical_features]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save preprocessor
os.makedirs("models", exist_ok=True)
joblib.dump(preprocessor, "models/preprocessor.pkl")

# -----------------------------
# Step 2: Define models
# -----------------------------
models = {
    "RandomForest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42),
    "XGBoost": XGBClassifier(eval_metric="mlogloss", random_state=42),
    "MLP": MLPClassifier(hidden_layer_sizes=(128,64), max_iter=500, random_state=42)
}

# -----------------------------
# Step 3: Train, Evaluate, Save
# -----------------------------
results = []
conf_matrices = {}

# For AUC ROC multi-class
lb = LabelBinarizer()
y_test_bin = lb.fit_transform(y_test)

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_processed, y_train)
    
    y_pred = model.predict(X_test_processed)
    y_prob = model.predict_proba(X_test_processed)
    
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    auc_roc = roc_auc_score(y_test_bin, y_prob, average="macro", multi_class="ovr")
    cm = confusion_matrix(y_test, y_pred, labels=lb.classes_)
    
    results.append({
        "Model": name,
        "Accuracy": acc,
        "F1-score": f1,
        "AUC-ROC": auc_roc
    })
    
    conf_matrices[name] = cm
    
    print(f"{name} Confusion Matrix:\n{cm}")
    print(f"Accuracy: {acc:.4f}, Macro F1: {f1:.4f}, AUC-ROC: {auc_roc:.4f}")
    
    joblib.dump(model, f"models/{name}_model.pkl")
    print(f"{name} saved ✅")

# -----------------------------
# Step 4: Summary Table
# -----------------------------
results_df = pd.DataFrame(results).sort_values(by="F1-score", ascending=False)
print("\n==== Model Comparison ====")
print(results_df)
results_df.to_csv("model_comparison.csv", index=False)

# -----------------------------
# Step 5: Visualizations
# -----------------------------
# Comparison bar chart
plt.figure(figsize=(8,6))
results_df.set_index("Model")[["Accuracy","F1-score","AUC-ROC"]].plot(kind="bar", figsize=(10,6))
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("model_performance.png")
plt.show()

# Confusion matrices
for name, cm in conf_matrices.items():
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=lb.classes_,
                yticklabels=lb.classes_)
    plt.title(f"{name} Confusion Matrix")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(f"{name}_confusion_matrix.png")
    plt.show()
