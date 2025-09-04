import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ============================
# 1. Load Dataset
# ============================
df = pd.read_csv("data/dataset.csv")

# ============================
# 2. Clean Dataset (Remove unwanted diseases)
# ============================
# List of diseases to remove
unwanted_diseases = [
    "unknown",
    "typhos",
    "other",
    "disease_x",
    "disease_y"
]

df = df[~df['prognosis'].isin(unwanted_diseases)]

# ============================
# 3. Split Features and Target
# ============================
X = df.iloc[:, :-1]   # symptoms
y = df.iloc[:, -1]    # prognosis (disease)

# ============================
# 4. Train-Test Split
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ============================
# 5. Train Model
# ============================
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ============================
# 6. Evaluate Model
# ============================
y_pred = model.predict(X_test)

print("✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ============================
# 7. Save Model
# ============================
pickle.dump(model, open("disease_model.pkl", "wb"))
print("💾 Model saved as disease_model.pkl")

# ============================
# 8. Save Symptom List
# ============================
symptom_list = df.columns[:-1].tolist()
pickle.dump(symptom_list, open("symptoms.pkl", "wb"))
print("💾 Symptoms list saved as symptoms.pkl")

print("🎉 Training complete!")
