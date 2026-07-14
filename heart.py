import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

df = pd.read_csv(
    "C:\\Users\\Kabir\\Desktop\\vspy\\Claude\\Scikit_learn\\Heart Disease\\heart_disease.csv"
)

x = df[
    [
        "age",
        "cp",
        "trestbps",
        "chol",
        "exang",
        "oldpeak",
        "slope",
        "ca",
        "thal",
    ]
]
y = df["target"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# model = DecisionTreeClassifier(max_depth=4) Model Evaluation: 0.852
model = RandomForestClassifier(n_estimators=100,random_state=42)
model.fit(x_train, y_train)

joblib.dump(model,"heart_deasise.pkl")

print(f"Model Evaluation: {model.score(x_test,y_test):.3f}")

y_pred = model.predict(x_test)
y_prob = model.predict_proba(x_test)


print(classification_report(y_test, y_pred))

features = x.columns
imortant = model.feature_importances_

plt.bar(features, imortant)
plt.xticks(rotation=45)
# plt.show()
