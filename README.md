# Heart Disease Prediction

یه مدل ML که پیش‌بینی میکنه آیا یه فرد در معرض بیماری قلبی هست یا نه.

## مدل
- الگوریتم: Random Forest
- دقت: 86.9%
- ویژگی‌ها: age, cp, trestbps, chol, exang, oldpeak, slope, ca, thal

## نحوه اجرا

1. نصب کتابخونه‌ها:
```
pip install flask scikit-learn pandas numpy joblib matplotlib
```

2. اجرای سرور:
```
python app.py
```

3. برو به:
```
http://127.0.0.1:5000
```
