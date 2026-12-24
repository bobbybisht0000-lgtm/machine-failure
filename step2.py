import pandas as pd
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

data = fetch_ucirepo(id=601)
X = pd.get_dummies(data.data.features)   # turns "Type" into numbers
y = data.data.targets["Machine failure"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced")
    ),
    "Random Forest": RandomForestClassifier(class_weight="balanced", random_state=42),
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(name)
    print(classification_report(y_test, model.predict(X_test)))