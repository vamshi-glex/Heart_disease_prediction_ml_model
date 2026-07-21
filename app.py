from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)


# Load the saved model and scaler

model = joblib.load(
    'heart_disease_model.pkl'
)

scaler = joblib.load(
    'scaler.pkl'
)


@app.route('/')
def home():

    return render_template(
        'index.html'
    )


@app.route('/predict', methods=['POST'])
def predict():

    # Get values from the form

    age = float(request.form['age'])
    sex = float(request.form['sex'])
    cp = float(request.form['cp'])
    trestbps = float(request.form['trestbps'])
    chol = float(request.form['chol'])
    fbs = float(request.form['fbs'])
    restecg = float(request.form['restecg'])
    thalach = float(request.form['thalach'])
    exang = float(request.form['exang'])
    oldpeak = float(request.form['oldpeak'])
    slope = float(request.form['slope'])
    ca = float(request.form['ca'])
    thal = float(request.form['thal'])


    # Create input array

    user_data = np.array([[
        age,
        sex,
        cp,
        trestbps,
        chol,
        fbs,
        restecg,
        thalach,
        exang,
        oldpeak,
        slope,
        ca,
        thal
    ]])


    # Scale the input

    user_data_scaled = scaler.transform(
        user_data
    )


    # Make prediction

    prediction = model.predict(
        user_data_scaled
    )


    if prediction[0] == 1:

        result = "Heart Disease Detected"

    else:

        result = "No Heart Disease Detected"


    return render_template(
        'index.html',
        prediction=result
    )


if __name__ == '__main__':

    app.run(
        debug=True
    )