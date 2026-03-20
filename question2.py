from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# loading dataset (THIS WAS MISSING)
data = load_breast_cancer()

# creating X and y
X = data.data
y = data.target

# splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# creating decision tree with entropy
dt = DecisionTreeClassifier(criterion="entropy", random_state=42)

# training
dt.fit(X_train, y_train)

# predictions
y_train_pred = dt.predict(X_train)
y_test_pred = dt.predict(X_test)

# accuracy
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))

# Entropy measures uncertainty in the dataset and the tree tries to reduce it.
# The model likely overfits because training accuracy is very high compared to test accuracy.