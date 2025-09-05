# train.py
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("kanpur.csv")
print("✅ Dataset loaded, shape:", df.shape)

# 2. Create target column (categorize weather)
def categorize_weather(row):
    if row['precipMM'] > 0.5:
        return 'Rainy'
    elif row['cloudcover'] > 50:
        return 'Cloudy'
    else:
        return 'Clear'

df['weather_condition'] = df.apply(categorize_weather, axis=1)
print("✅ Target column created: weather_condition")
print(df['weather_condition'].value_counts())

# 3. Features (exclude precipMM and cloudcover since they define target)
features = ['maxtempC', 'mintempC', 'tempC', 'humidity', 
            'pressure', 'windspeedKmph', 'visibility']

X = df[features]
y = df['weather_condition']

# Encode target labels
le = LabelEncoder()
y = le.fit_transform(y)

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("\nShapes:")
print("X_train:", X_train.shape, "| X_test:", X_test.shape)

# 5. Random Forest model
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

print("\n--- Random Forest Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))

# 6. Decision Tree model
dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)
y_pred_dt = dt_model.predict(X_test)

print("\n--- Decision Tree Results ---")
print("Accuracy:", accuracy_score(y_test, y_pred_dt))
print(classification_report(y_test, y_pred_dt))

# 7. Cross-validation for Random Forest
scores = cross_val_score(rf_model, X, y, cv=5)
print("\nCross-validation scores (RF):", scores)
print("Mean Accuracy (RF):", scores.mean())

# 8. Save model + features + encoder
with open("weather_rf_model.pkl", "wb") as f:
    pickle.dump((rf_model, features, le), f)

print("\n✅ Model, features, and label encoder saved as weather_rf_model.pkl")
