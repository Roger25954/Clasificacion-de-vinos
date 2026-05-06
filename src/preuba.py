import joblib
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,classification_report

data = load_wine()

X_train, X_test, y_train, y_test = train_test_split(data.data,data.target,test_size=0.2)

model = joblib.load("modelo.pkl")

pred = model.predict(X_test)

print(confusion_matrix(y_test,pred))
print(classification_report(y_test,pred))