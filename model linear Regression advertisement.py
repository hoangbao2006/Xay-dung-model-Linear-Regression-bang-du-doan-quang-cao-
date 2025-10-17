import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

data={
    'TV':[230.1,44.5,17.2,151.5,180.8,8.7,57.5,120.2,8.6,199.8],
    'Radio':[37.8,39.3,45.9,41.3,10.8,48.9,32.8,19.6,2.1,2.6],
    'Newspaper':[69.2,45.1,69.3,58.5,58.4,75.0,23.5,11.6,1.0,21.2],
    'Sales':[22.1,10.4,9.3,18.5,12.9,7.2,11.8,13.2,4.8,10.6]
}
df=pd.DataFrame(data)
print (df.head())

x=df[['TV','Radio','Newspaper']]
y=df['Sales']

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

model=LinearRegression()
model.fit(x_train,y_train)

y_pred=model.predict(x_test)
print ("He so hoi quy (coefficients):",model.coef_)
print ("He so chan (intercept):",model.intercept_)

mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)

print (f"MAE:{mae:.2f}")
print (f"MSE:{mse:.2f}")
print (f"R2:{r2:.2f}")

plt.scatter(y_test,y_pred,color='blue',label='du lieu du doan')
plt.plot([y_test.min(),y_test.max()],[y_test.min(),y_test.max],color='red',linewidth=2,label='Duong y=x (du doan bang du doan )')
plt.xlabel("gia tri thuc te (Actual Sales)")
plt.ylabel("Gia tri du doan (Predicted sales)")
plt.title ("Bieu do so sanh thuc te vs du doan")
plt.show ()