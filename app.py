from flask import Flask, render_template, request
import pickle
import numpy as np
 
app = Flask(__name__)
 
# Load Model
model = pickle.load(open('model.pkl', 'rb'))
 
# Home Page
@app.route('/')
def home():
    return render_template('index.html')
 
# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():
 
   
    email_length = float(request.form['email_length'])
    links = float(request.form['links'])
    spam_words = float(request.form['spam_words'])
 
    features = np.array([[email_length, links, spam_words]])
 
    prediction = model.predict(features)[0]
 
    if prediction == 1:
        result = "Spam Email"
    else:
        result = "Not Spam"
 
    return render_template(
        'index.html',
        prediction_text=f"Prediction Result: {result}"
    )
 
# Run Flask
if __name__ == '__main__':
    app.run(debug=True)