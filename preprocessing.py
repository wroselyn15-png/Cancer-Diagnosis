
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/BAN6440 M5 mdanderson_cancer_diagnosis.csv")

# Remove duplicate records
df = df.drop_duplicates()

# Check missing values
print(df.isnull().sum())

# Separate features and target
X = df.drop(columns=["patient_id", "diagnosis"])
y = df["diagnosis"]

# Split into training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

# Split temporary data into validation and testing
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

# Feature scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)
import joblib

joblib.dump(scaler, "cancer_scaler.pkl")