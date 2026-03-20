from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
import pandas as pd

# loading dataset
data = load_breast_cancer()

# creating X and y
X = data.data
y = data.target

# splitting the data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# creating a constrained decision tree
dt_constrained = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=4,
    random_state=42
)

# training the model
dt_constrained.fit(X_train, y_train)

# predictions
y_train_pred = dt_constrained.predict(X_train)
y_test_pred = dt_constrained.predict(X_test)

# accuracy
print("Training Accuracy:", accuracy_score(y_train, y_train_pred))
print("Test Accuracy:", accuracy_score(y_test, y_test_pred))

# getting feature importances
feature_importances = pd.DataFrame({
    "Feature": data.feature_names,
    "Importance": dt_constrained.feature_importances_
})

feature_importances = feature_importances.sort_values(
    by="Importance", ascending=False
)

print("\nTop 5 Most Important Features:")
print(feature_importances.head(5))

# Controlling model complexity helps reduce overfitting because the tree is not allowed
# to grow too deep and memorize the training data.
# Feature importance improves interpretability because it shows which variables
# contribute the most to the model’s decisions.