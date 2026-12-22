import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression

df=pd.read_csv(r"C:\Users\Rashi Juneja\OneDrive\Desktop\GCP\ML Oops\Data.csv")
x=df[['hours']]
y=df[['marks']]

model=LinearRegression()
model.fit(x,y)
# job lib is used to save model
joblib.dump(model,"model.pkl")

print("Model trained successfully")