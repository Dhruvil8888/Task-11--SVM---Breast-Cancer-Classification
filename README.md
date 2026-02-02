# Task 11: SVM – Breast Cancer Classification

## 📌 Overview
This project applies **Support Vector Machines (SVM)** to classify breast cancer tumors as **malignant or benign** using the **Scikit-learn Breast Cancer dataset**.  
It demonstrates **kernel-based learning, feature scaling, hyperparameter tuning**, and **robust evaluation using ROC–AUC**.

---

## 🛠 Tools & Technologies
- Python  
- Scikit-learn  
- Pandas  
- Matplotlib  

---

## 📊 Dataset
**Sklearn Breast Cancer Dataset**

```python
from sklearn.datasets import load_breast_cancer
data = load_breast_cancer()
Samples: 569

Features: 30 numeric features

Target:

0 → Malignant

1 → Benign

📂 Project Structure
task-11-svm-breast-cancer/
│
├── notebooks/
│   └── Task11_SVM_BreastCancer.ipynb
│
├── models/
│   └── svm_pipeline.pkl
│
├── visuals/
│   └── roc_curve.png
│
├── README.md
└── requirements.txt
🔹 Step 1: Load Data & Inspect
import pandas as pd
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print(y.value_counts())
🔹 Step 2: Feature Scaling
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
🔹 Step 3: Baseline SVM (Linear Kernel)
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

svm_linear = SVC(kernel="linear", probability=True)
svm_linear.fit(X_train, y_train)

print("Linear SVM Accuracy:",
      accuracy_score(y_test, svm_linear.predict(X_test)))
🔹 Step 4: RBF Kernel SVM
svm_rbf = SVC(kernel="rbf", probability=True)
svm_rbf.fit(X_train, y_train)

print("RBF SVM Accuracy:",
      accuracy_score(y_test, svm_rbf.predict(X_test)))
🔹 Step 5: Hyperparameter Tuning (GridSearchCV)
from sklearn.model_selection import GridSearchCV

param_grid = {
    "C": [0.1, 1, 10],
    "gamma": [0.01, 0.1, 1]
}

grid = GridSearchCV(SVC(kernel="rbf", probability=True),
                    param_grid, cv=5, scoring="roc_auc")

grid.fit(X_train, y_train)

print("Best Params:", grid.best_params_)
best_model = grid.best_estimator_
🔹 Step 6: Confusion Matrix & Classification Report
from sklearn.metrics import confusion_matrix, classification_report

y_pred = best_model.predict(X_test)
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred))
🔹 Step 7: ROC Curve & AUC
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

y_prob = best_model.predict_proba(X_test)[:,1]

fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr, label="AUC = " + str(round(roc_auc,2)))
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()
🔹 Step 8: Save Model Pipeline
import joblib

joblib.dump(best_model, "svm_pipeline.pkl")
📈 Sample Results (Typical)
Model	Accuracy	AUC
Linear SVM	~96%	0.97
RBF SVM	~98%	0.99
