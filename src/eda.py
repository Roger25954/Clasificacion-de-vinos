from sklearn.datasets import load_wine
import pandas as pd

data = load_wine()
df = pd.DataFrame(data.data, columns=data.feature_names)

print(df.head())
print(df.describe())
print(df.corr())