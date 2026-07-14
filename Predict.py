import joblib as jb
import numpy as np

model = jb.load("heart_deasise.pkl")
"""
age — سن
cp — نوع درد سینه (0 تا 3)
trestbps — فشار خون
chol — کلسترول
exang — درد سینه هنگام ورزش (0 یا 1)
oldpeak — افت ST در نوار قلب
slope — شیب ST
ca — تعداد رگ‌های اصلی (0 تا 3)
thal — نوع تالاسمی (0 تا 3)
"""
age = int(input("Age: "))
cp =  int(input("CP(0,3): "))
trestbps = int(input("trestbps: "))
chol = int(input("Chol: "))
exang = int(input("Exang(0,1): "))
oldpeak = int(input("Old Peak: "))
slope = int(input("slope: "))
ca = int(input("ca(0,3): "))
thal = int(input("Thal(0,3): "))

passenger = np.array([[age,cp,trestbps,chol,exang,oldpeak,slope,ca,thal]])
precision = model.predict(passenger)

print(precision)