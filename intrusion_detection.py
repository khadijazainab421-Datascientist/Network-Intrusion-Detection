import pandas as pd

# Load Dataset
df = pd.read_csv("DrDoS_DNS.csv")

print("Dataset Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nFirst 5 Rows:")
print(df.head())
print("\nUnique Labels:")
print(df["label"].value_counts())
from sklearn.preprocessing import LabelEncoder

# Encode Target Column
le = LabelEncoder()
df["label"] = le.fit_transform(df["label"])

print("\nEncoded Labels:")
print(df["label"].value_counts())

print("\nLabel Mapping:")
for i, label in enumerate(le.classes_):
    print(i, "=", label)
    from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Features and Target
X = df.drop("label", axis=1)
y = df["label"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train Model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))