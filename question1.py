from sklearn.datasets import load_breast_cancer
import pandas as pd

# load dataset
data = load_breast_cancer()

# create feature matrix X and target vector y
X = data.data
y = data.target

# report shapes
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

# report class counts
print("\nTarget names:", data.target_names)
print("Class counts:")
print(pd.Series(y).value_counts())

# The dataset is slightly imbalanced because the benign class has more samples than the malignant class.
# Class balance is important because if one class is much larger, a model may become biased toward that class.
# This can make the model look accurate overall while still performing poorly on the smaller class.