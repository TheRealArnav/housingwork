import numpy as np
import matplotlib.pyplot as mp
import pandas as pd

file = pd.read_csv("C:\Machine_Learning\HousingData.csv")

file.info()
print(file.isnull().sum())

crime = file["CRIM"].mean()
file["CRIM"] = file["CRIM"].fillna(crime)

zn = file["ZN"].mean()
file["ZN"] = file["ZN"].fillna(zn)

indus = file["INDUS"].mean()
file["INDUS"] = file["INDUS"].fillna(indus)

lstat = file["LSTAT"].mean()
file["LSTAT"] = file["LSTAT"].fillna(lstat)

chas = file["CHAS"].mean()
file["CHAS"] = file["CHAS"].fillna(chas)

age = file["AGE"].mean()
file["AGE"] = file["AGE"].fillna(age)



X = file[["CRIM","RM","DIS","TAX","LSTAT","PTRATIO","INDUS","ZN","NOX","CHAS","AGE","B","RAD"]]
y = file["MEDV"]

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test = train_test_split(X,y,random_state=82536,test_size=0.2)


from sklearn.linear_model import LinearRegression

Regression = LinearRegression()

Regression.fit(x_train,y_train)
print(Regression.coef_,Regression.intercept_)

y_pred = Regression.predict(x_test)

from sklearn.metrics import root_mean_squared_error

error = root_mean_squared_error(y_test, y_pred)
print(error)