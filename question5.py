from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# loading dataset
data = load_breast_cancer()

# creating X and y
X = data.data
y = data.target

# splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# constrained decision tree
# -----------------------------
dt_constrained = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=4,
    random_state=42
)

dt_constrained.fit(X_train, y_train)

y_test_pred_dt = dt_constrained.predict(X_test)

# confusion matrix for decision tree
cm_dt = confusion_matrix(y_test, y_test_pred_dt)

disp_dt = ConfusionMatrixDisplay(confusion_matrix=cm_dt, display_labels=data.target_names)
disp_dt.plot()
plt.title("Constrained Decision Tree Confusion Matrix")
plt.show()

# -----------------------------
# neural network
# -----------------------------
# scaling features for neural network
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)

mlp.fit(X_train_scaled, y_train)

y_test_pred_nn = mlp.predict(X_test_scaled)

# confusion matrix for neural network
cm_nn = confusion_matrix(y_test, y_test_pred_nn)

disp_nn = ConfusionMatrixDisplay(confusion_matrix=cm_nn, display_labels=data.target_names)
disp_nn.plot()
plt.title("Neural Network Confusion Matrix")
plt.show()

# The neural network is preferred for this task because it achieved higher accuracy
# and appears to generalize better than the constrained decision tree.

# Advantage of Decision Tree:
# The decision tree is easy to interpret because its splits and rules can be understood clearly.

# Limitation of Decision Tree:
# It can still overfit the data if the tree becomes too complex.

# Advantage of Neural Network:
# The neural network can learn more complex patterns in the data and often gives stronger performance.

# Limitation of Neural Network:
# It is harder to interpret because it does not provide simple decision rules like a tree.