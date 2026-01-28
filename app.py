from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# Load saved components

with open("churn_model_2.pkl", 'rb') as file:
    model = pickle.load(file)

with open("scaler_2.pkl", 'rb') as file:
    scaler = pickle.load(file)

with open("encoder_2.pkl", 'rb') as file:
    encoder = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # 1. Extract values as simple Python types
        geo = str(request.form["Geography"])
        gen = str(request.form["Gender"])
        age = int(request.form["Age"])
        ten = int(request.form["Tenure"])



        # MANUAL ENCODING (No OrdinalEncoder object) because it was misbehaving for some reason.
        # pandas and sklearn's '.transform()' method were having name conflicts.

        geo_map = {"France": 0.0, "Germany": 1.0, "Spain": 2.0}  # encoded in float as in ML file
        gen_map = {"Female": 0.0, "Male": 1.0}

        # .get() prevents crashes if a value is missing
        geo_encoded = geo_map.get(geo, 0.0) 
        gen_encoded = gen_map.get(gen, 0.0)

        # 3. Create DataFrame for Scaling(as i scalled the dataframe in the ML model) 
        df = pd.DataFrame([[geo_encoded, gen_encoded, age, ten]], 
                          columns=["Geography", "Gender", "Age", "Tenure"])

        # 4. Scale and Predict
        X_scaled = scaler.transform(df)
        prediction = model.predict(X_scaled)[0]

        result = "Customer will CHURN" if prediction == 1 else "Customer will STAY"
        return render_template("index.html", prediction=result)


        '''inp_dict = {
            "Geography": request.form["Geography"],
            "Gender": request.form["Gender"],
            "Age": int(request.form["Age"]),
            "Tenure": int(request.form["Tenure"])
        }

        # Make a single-row DataFrame
        df = pd.DataFrame([inp_dict])

        # Select categorical columns
        cat_cols = ["Geography", "Gender"]  # hardcode to match training exactly

        # Encode categorical columns → returns NumPy array
        cat_encoded = encoder.transform(df[cat_cols])

        # Convert back to DataFrame with the same columns
        df_encoded = pd.DataFrame(cat_encoded, columns=cat_cols)

        # Add numeric columns
        df_encoded["Age"] = df["Age"]
        df_encoded["Tenure"] = df["Tenure"]
        


        df_scaled = scaler.transform(df_encoded)

        prediction = model.predict(df_scaled)[0]

        result = "Customer will CHURN" if prediction == 1 else "Customer will STAY"

        return render_template("index.html", prediction=result) '''

    except Exception as e:
        print(e)


if __name__ == "__main__":
    app.run(debug=True)
