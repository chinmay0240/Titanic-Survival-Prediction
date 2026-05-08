import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import accuracy_score

# Load data
data = pd.read_csv("train.csv")

cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = data[cols].copy()
y = data["Survived"]

X["Age"] = X["Age"].fillna(X["Age"].median())
X["Fare"] = X["Fare"].fillna(X["Fare"].median())
X["Embarked"] = X["Embarked"].fillna(X["Embarked"].mode()[0])

X["FamilySize"] = X["SibSp"] + X["Parch"]
X["PricePerHead"] = X["Fare"] / (X["FamilySize"] + 1)

encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

encoded_cols = encoder.fit_transform(X[["Sex", "Embarked"]])
encoded_ = pd.DataFrame(encoded_cols, columns=encoder.get_feature_names_out(["Sex", "Embarked"]))

X = X.drop(["Sex", "Embarked"], axis=1)
X = pd.concat([X.reset_index(drop=True), encoded_], axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


model = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)

pred = model.predict(X_test)
print(f"Final Accuracy: {accuracy_score(y_test, pred) * 100:.2f}%")

# Test Case 
test = pd.DataFrame([{
    "Pclass": 3, "Sex": "male", "Age": 25, "SibSp": 0, "Parch": 0,
    "Fare": 8.05, "Embarked": "S"
}])

test["FamilySize"] = test["SibSp"] + test["Parch"]
test["PricePerHead"] = test["Fare"] / (test["FamilySize"] + 1)

test_encoded = encoder.transform(test[["Sex", "Embarked"]])
test_encoded_ = pd.DataFrame(test_encoded, columns=encoder.get_feature_names_out(["Sex", "Embarked"]))

test_me = test.drop(["Sex", "Embarked"], axis=1)
test_me = pd.concat([test_me.reset_index(drop=True), test_encoded_], axis=1)

# Result
res = model.predict(test_me)[0]
print("Result:", "Survived" if res == 1 else "Died")
