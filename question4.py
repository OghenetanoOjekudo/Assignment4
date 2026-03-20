from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

# loading dataset
data = load_breast_cancer()

# creating X and y
X = data.data
y = data.target

# splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# scaling the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# creating neural network (MLP = multi-layer perceptron)
mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=500, random_state=42)

# training
mlp.fit(X_train_scaled, y_train)

# predictions
y_train_pred = mlp.predict(X_train_scaled)
y_test_pred = mlp.predict(X_test_scaled)

# accuracy
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))

# Feature scaling is necessary because neural networks are sensitive to the scale of input data.
# Without scaling, some features may dominate and make training less effective.

# An epoch represents one full pass through the training dataset during model training.