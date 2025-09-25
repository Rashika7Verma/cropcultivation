from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Load the model
MODEL_PATH = os.path.join(os.getcwd(), "model.pkl")
with open(MODEL_PATH, 'rb') as model_file:
    loaded_model = pickle.load(model_file)

@app.before_request
def before_request():
    if request.method == 'POST' and request.headers['Content-Type'] != 'application/json':
        return jsonify(message='Invalid Content-Type'), 400

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    required_fields = ['Nitrogen', 'Phosporus', 'Potassium', 'Temperature', 'Humidity', 'pH', 'Rainfall']

    for field in required_fields:
        if field not in data:
            return jsonify({'message': f'Missing field: {field}'}), 400

    try:
        N = int(data['Nitrogen'])
        P = int(data['Phosporus'])
        K = int(data['Potassium'])
        temp = float(data['Temperature'])
        humidity = float(data['Humidity'])
        ph = float(data['pH'])
        rainfall = float(data['Rainfall'])
    except ValueError as e:
        return jsonify({'message': 'Invalid data type provided.'}), 400

    feature_list = [N, P, K, temp, humidity, ph, rainfall]
    single_pred = np.array(feature_list).reshape(1, -1)

    prediction = loaded_model.predict(single_pred)

    crop_dict = {
        1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut", 6: "Papaya", 7: "Orange",
        8: "Apple", 9: "Muskmelon", 10: "Watermelon", 11: "Grapes", 12: "Mango", 13: "Banana",
        14: "Pomegranate", 15: "Lentil", 16: "Blackgram", 17: "Mungbean", 18: "Mothbeans",
        19: "Pigeonpeas", 20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
    }

    crop = crop_dict.get(prediction[0], "Unknown")
    result = "{} is the best crop to be cultivated right there".format(crop)

    return jsonify({'prediction': result})

if __name__ == '__main__':
    app.run(debug=True)
