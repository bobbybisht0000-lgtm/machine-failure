import joblib
import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

data = fetch_ucirepo(id=601)
X = pd.get_dummies(data.data.features)
y = data.data.targets["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(class_weight="balanced", random_state=42)
model.fit(X_train, y_train)

threshold = 0.3
pred = (model.predict_proba(X_test)[:, 1] >= threshold).astype(int)
print(classification_report(y_test, pred))

joblib.dump({"model": model, "threshold": threshold, "columns": list(X.columns)}, "model.pkl")
print("Model saved")