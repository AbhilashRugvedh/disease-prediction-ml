# app.py
from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model and symptoms list
model = pickle.load(open("disease_model.pkl", "rb"))
symptom_list = pickle.load(open("symptoms.pkl", "rb"))

@app.route("/")
def index():
    return render_template("index.html", symptoms=symptom_list)

@app.route("/predict", methods=["POST"])
def predict():
    selected_symptoms = request.form.getlist("symptoms")

    # Create input vector
    input_vector = [1 if symptom in selected_symptoms else 0 for symptom in symptom_list]
    prediction = model.predict([input_vector])[0]

    return render_template("index.html", symptoms=symptom_list, result=prediction)

if __name__ == "__main__":
    app.run(debug=True)
