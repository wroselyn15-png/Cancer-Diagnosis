
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    roc_auc_score
)

from preprocessing import X_test, y_test

# Load saved ANN
model = tf.keras.models.load_model(
    "cancer_diagnosis_ann.keras"
)

# Evaluate model
results = model.evaluate(X_test, y_test)

print("\nTest Evaluation:")
for name, value in zip(model.metrics_names, results):
    print(name, ":", value)

# Generate predictions
probabilities = model.predict(X_test).ravel()

# Convert probabilities to binary predictions
predictions = (probabilities >= 0.5).astype(int)

# Accuracy
print("\nAccuracy:",
      accuracy_score(y_test, predictions))

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# AUC
print("ROC AUC:",
      roc_auc_score(y_test, probabilities))

# Confusion matrix
cm = confusion_matrix(y_test, predictions)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Class 0", "Class 1"],
    yticklabels=["Class 0", "Class 1"]
)

plt.xlabel("Predicted Diagnosis")
plt.ylabel("Actual Diagnosis")
plt.title("Cancer Diagnosis ANN - Confusion Matrix")
plt.show()
