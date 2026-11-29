from flask import Flask, render_template, request
import numpy as np
from catboost import CatBoostClassifier
from datetime import datetime

# Firebase
import firebase_admin
from firebase_admin import credentials, db

app = Flask(__name__)

# ==============================
# FIREBASE INIT
# ==============================
# Firebase


cred = credentials.Certificate("customer-churn-1cb40-firebase-adminsdk-fbsvc-30f105638a.json")

firebase_admin.initialize_app(cred, {
    'databaseURL': 'https://customer-churn-1cb40-default-rtdb.firebaseio.com/'
})
# ==============================
# LOAD MODEL
# ==============================
model = CatBoostClassifier()
model.load_model("churn_model.cbm")

# ==============================
# ROUTES
# ==============================

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    result = None

    if request.method == "POST":
        # Get form data
        credit_score = int(request.form["credit_score"])
        geography = request.form["geography"]
        gender = request.form["gender"]
        age = int(request.form["age"])
        tenure = int(request.form["tenure"])
        balance = float(request.form["balance"])
        num_products = int(request.form["num_products"])
        has_card = int(request.form["has_card"])
        is_active = int(request.form["is_active"])
        salary = float(request.form["salary"])

        # Encoding
        geo_map = {"France": 0, "Spain": 1, "Germany": 2}
        gender_map = {"Male": 0, "Female": 1}

        geo_val = geo_map[geography]
        gen_val = gender_map[gender]

        # Feature Engineering
        age_balance = age * balance
        tenure_products = tenure * num_products
        active_balance = is_active * balance
        credit_age = credit_score * age
        products_per_tenure = num_products / (tenure + 1)

        churn_risk = (
            age * 0.3 +
            balance * 0.00001 +
            (1 - is_active) * 2 +
            num_products * -0.5
        )

        data = np.array([[credit_score, geo_val, gen_val, age, tenure,
                          balance, num_products, has_card, is_active, salary,
                          age_balance, tenure_products, active_balance,
                          credit_age, products_per_tenure, churn_risk]])

        prob = model.predict_proba(data)[0][1]
        result = "Churn" if prob > 0.5 else "No Churn"

        # Save to Firebase
        ref = db.reference("predictions")
        ref.push({
            "credit_score": credit_score,
            "geography": geography,
            "gender": gender,
            "age": age,
            "tenure": tenure,
            "balance": balance,
            "num_products": num_products,
            "has_card": has_card,
            "is_active": is_active,
            "salary": salary,
            "prediction": result,
            "probability": float(prob),
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        })

        result = f"{result} (Probability: {prob:.2f})"

    return render_template("predict.html", result=result)

# ==============================
# RUN
# ==============================
if __name__ == "__main__":
    app.run(debug=True)