import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("health_data.csv")


target_col = "Diabetes"


X = df.drop(target_col, axis=1)
y = df[target_col]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestClassifier()
model.fit(X_train, y_train)

print("Model Accuracy:", model.score(X_test, y_test))

import joblib

joblib.dump(model, "diabetes_model.pkl")
print("Model saved successfully!")
sample = [[45, 130, 180, 90]]  # Age, BP, Cholesterol, HeartRate

prediction = model.predict(sample)
print("Prediction:", prediction)


