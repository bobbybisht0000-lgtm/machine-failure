import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, cross_val_predict
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

data = fetch_ucirepo(id=601)
X = pd.get_dummies(data.data.features)
y = data.data.targets["Machine failure"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

model = RandomForestClassifier(class_weight="balanced", random_state=42)

# choose the threshold using training data only
probs = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba")[:, 1]

for t in [0.5, 0.4, 0.3, 0.2, 0.1]:
    pred = (probs >= t).astype(int)
    print(t,
          "precision", round(precision_score(y_train, pred), 2),
          "recall", round(recall_score(y_train, pred), 2),
          "f1", round(f1_score(y_train, pred), 2))