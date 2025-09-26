from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
import joblib

X_train, X_test, y_train, y_test, _ = joblib.load("preprocessed_data.pkl")
model = joblib.load("models/RandomForest_model.pkl")  # Example

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Macro F1-score:", f1_score(y_test, y_pred, average="macro"))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# AUC ROC (multi-class)
from sklearn.preprocessing import LabelBinarizer
lb = LabelBinarizer()
y_test_bin = lb.fit_transform(y_test)
y_score = model.predict_proba(X_test)
auc_roc = roc_auc_score(y_test_bin, y_score, average="macro", multi_class="ovr")
print("AUC ROC Score:", auc_roc)
