from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

data = load_wine()

X_train, X_test, y_train, y_test = train_test_split(data.data,data.target,test_size=0.2)

m1 = RandomForestClassifier()
m2 = LogisticRegression(max_iter=5000)

m1.fit(X_train,y_train)
m2.fit(X_train,y_train)

a1 = accuracy_score(y_test,m1.predict(X_test))
a2 = accuracy_score(y_test,m2.predict(X_test))

best = m1 if a1>a2 else m2

joblib.dump(best,"modelo.pkl")

print("RF:",a1)
print("LR:",a2)
print("Modelo guardado")