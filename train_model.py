import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# 🔹 Load dataset
df = pd.read_csv('dataset/landmarks_data.csv')
X = df.iloc[:, :-1]
y = df.iloc[:, -1]

# 🔹 Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 🔹 Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# 🔹 Evaluate
accuracy = model.score(X_test, y_test)
print(f"✅ Model accuracy: {accuracy:.2f}")

# 🔹 Save model
with open('gesture_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("✅ Model saved as gesture_model.pkl")