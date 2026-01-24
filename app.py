from flask import Flask, render_template, request
import joblib
import pandas as pd
import os


app = Flask(__name__)

# Load the model
model = joblib.load('model/house_price_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user input from form
    features = [float(x) for x in request.form.values()]
    input_df = pd.DataFrame([features])
    
    # Predict
    prediction = model.predict(input_df)[0]
    return render_template('index.html', prediction_text=f'Predicted House Price: ${prediction:,.2f}')

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
