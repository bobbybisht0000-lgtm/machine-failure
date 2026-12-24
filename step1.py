from ucimlrepo import fetch_ucirepo

data = fetch_ucirepo(id=601)
X = data.data.features
y = data.data.targets

print(X.shape)
print(X.head())
print(X.isnull().sum())
print(y["Machine failure"].value_counts())