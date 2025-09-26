import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer

# Load dataset
df = pd.read_csv("data/k8s_ready_dataset.csv")

# Features and label
X = df.drop(columns=["timestamp", "k8s_label"])
y = df["k8s_label"]

# Identify categorical and numeric features
categorical_features = ["namespace", "pod_id"]
numeric_features = [col for col in X.columns if col not in categorical_features]

# Preprocessing: scale numeric, one-hot encode categorical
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

# Fit & transform train set, transform test set
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# Save processed data for training
import joblib
joblib.dump((X_train_processed, X_test_processed, y_train, y_test, preprocessor), "preprocessed_data.pkl")
print("✅ Preprocessing complete and saved.")
