import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE
import matplotlib.pyplot as plt
import joblib, os

data = pd.read_csv("data/creditcard_sample.csv")
X, y = data.drop("Class", axis=1), data["Class"]
X = StandardScaler().fit_transform(X)
X_res, y_res = SMOTE().fit_resample(X, y)

X_train, X_test, y_train, y_test = train_test_split(X_res, y_res, test_size=0.3, random_state=42)

lr = LogisticRegression(max_iter=1000).fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)

for name, model in [("Logistic Regression", lr), ("Random Forest", rf)]:
    y_pred = model.predict(X_test)
    print(f"\\n{name} Results:")
    print(classification_report(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))

os.makedirs("models", exist_ok=True)
joblib.dump(rf, "models/fraud_model.pkl")
print("Model saved to models/fraud_model.pkl")

# Optional plot
cm = confusion_matrix(y_test, rf.predict(X_test))
plt.imshow(cm, cmap="Greens")
plt.title("Random Forest Confusion Matrix")
for (i, j), val in np.ndenumerate(cm):
    plt.text(j, i, val, ha="center", va="center")
plt.show()
