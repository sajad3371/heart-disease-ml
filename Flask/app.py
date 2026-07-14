from flask import Flask, jsonify, request
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("heart_deasise.pkl")


@app.route("/")
def home():
    return open(r"C:\Users\Kabir\Desktop\vspy\Claude\Scikit_learn\Heart Disease\Flask\templates\index.html", encoding="utf-8").read()


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    passenger = np.array(
        [
            [
                data["age"],
                data["cp"],
                data["trestbps"],
                data["chol"],
                data["exang"],
                data["oldpeak"],
                data["slope"],
                data["ca"],
                data["thal"],
            ]
        ]
    )
    precision = model.predict(passenger)
    result = "Healthy" if precision[0] == 1 else "Deasise"
    return jsonify({"Result": result})


@app.route("/prdeict_from", methods=["POST"])
def predit_from():
    age = int(request.form["age"])
    cp = int(request.form["cp"])
    trestbps = int(request.form["trestbps"])
    chol = int(request.form["chol"])
    exang = int(request.form["exang"])
    oldpeak = int(request.form["oldpeak"])
    slope = int(request.form["slope"])
    ca = int(request.form["ca"])
    thal = int(request.form["thal"])
    passenger = np.array([[age, cp, trestbps, chol, exang, oldpeak, slope, ca, thal]])
    precision = model.predict(passenger)
    result = "Disease" if precision[0] == 1 else "Healthy"
    return f"<h1>نتیجه: {result}</h1>"


if __name__ == "__main__":
    app.run(debug=True)
