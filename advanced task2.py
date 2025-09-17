# Import libraries
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

# Step 1: Load dataset (only 2 classes for binary classification)
iris = datasets.load_iris()
X = iris.data[iris.target != 2, :2]  # take only first 2 features for visualization
y = iris.target[iris.target != 2]

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 3: Train SVM with Linear and RBF kernels
svm_linear = SVC(kernel="linear", probability=True, random_state=42)
svm_rbf = SVC(kernel="rbf", probability=True, random_state=42)

svm_linear.fit(X_train, y_train)
svm_rbf.fit(X_train, y_train)

# Step 4: Predictions
y_pred_linear = svm_linear.predict(X_test)
y_pred_rbf = svm_rbf.predict(X_test)

# Evaluation
print("Linear Kernel SVM:")
print(classification_report(y_test, y_pred_linear))
print("\nRBF Kernel SVM:")
print(classification_report(y_test, y_pred_rbf))

# Step 5: ROC Curve for comparison
y_score_linear = svm_linear.predict_proba(X_test)[:, 1]
y_score_rbf = svm_rbf.predict_proba(X_test)[:, 1]

fpr_lin, tpr_lin, _ = roc_curve(y_test, y_score_linear)
fpr_rbf, tpr_rbf, _ = roc_curve(y_test, y_score_rbf)

plt.plot(fpr_lin, tpr_lin, label="Linear SVM (AUC = %.2f)" % roc_auc_score(y_test, y_score_linear))
plt.plot(fpr_rbf, tpr_rbf, label="RBF SVM (AUC = %.2f)" % roc_auc_score(y_test, y_score_rbf))
plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.show()

# Step 6: Decision boundary visualization
def plot_decision_boundary(model, X, y, title):
    h = .02
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", cmap=plt.cm.coolwarm)
    plt.title(title)
    plt.show()

plot_decision_boundary(svm_linear, X, y, "Decision Boundary - Linear SVM")
plot_decision_boundary(svm_rbf, X, y, "Decision Boundary - RBF SVM")
