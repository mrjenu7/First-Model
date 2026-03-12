from flask import Flask, render_template_string, request, jsonify
import pandas as pd
import joblib
import numpy as np

# read data
_df = pd.read_csv('netflix_titles.csv')

# load trained model
model = joblib.load('netflix_model.joblib')

app = Flask(__name__)

# HTML template with data table and prediction form
tpl = """
<!doctype html>
<html>
<head>
    <meta charset='utf-8'>
    <title>Netflix Titles - Model</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        table { border-collapse: collapse; width: 100%; margin-top: 20px; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        .prediction-section { margin-top: 40px; padding: 20px; background-color: #f9f9f9; border-radius: 5px; }
        input, button { padding: 8px; margin: 5px; }
        button { background-color: #4CAF50; color: white; cursor: pointer; border: none; border-radius: 3px; }
        button:hover { background-color: #45a049; }
        .result { margin-top: 15px; padding: 10px; background-color: #e7f3fe; border-left: 4px solid #2196F3; }
    </style>
    <script>
        function predictType() {
            const country_num = parseFloat(document.getElementById('country').value) || 0;
            const rating_num = parseFloat(document.getElementById('rating').value) || 0;
            const duration = parseFloat(document.getElementById('duration').value) || 0;
            const year = parseFloat(document.getElementById('year').value) || 0;
            
            fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    country_num: country_num,
                    rating_num: rating_num,
                    duration_numeric: duration,
                    year_added: year
                })
            })
            .then(response => response.json())
            .then(data => {
                const resultDiv = document.getElementById('result');
                const prediction = data.prediction === 1 ? 'Movie' : 'TV Show';
                resultDiv.innerHTML = `<strong>Prediction:</strong> ${prediction}`;
            })
            .catch(error => console.error('Error:', error));
        }
    </script>
</head>
<body>
    <h1>Netflix Titles Data</h1>
    {{ table|safe }}
    
    <div class="prediction-section">
        <h2>Predict Type (Movie or TV Show)</h2>
        <p>Enter features to predict content type:</p>
        <input type="number" id="country" placeholder="Country code (0-100)" min="0" max="100" step="1" />
        <input type="number" id="rating" placeholder="Rating code (0-10)" min="0" max="10" step="1" />
        <input type="number" id="duration" placeholder="Duration (minutes/seasons)" min="0" step="1" />
        <input type="number" id="year" placeholder="Year Added" min="2000" max="2025" step="1" />
        <button onclick="predictType()">Predict</button>
        <div id="result"></div>
    </div>
</body>
</html>
"""

@app.route('/')
def show_table():
    html_table = _df.to_html(classes='data', index=False, max_rows=100)
    return render_template_string(tpl, table=html_table)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        # Create a feature array in the same order the model expects
        features = np.array([[
            data.get('country_num', 0),
            data.get('rating_num', 0),
            data.get('duration_numeric', 0),
            data.get('year_added', 2020)
        ]])
        
        prediction = model.predict(features)[0]
        return jsonify({'prediction': int(prediction)})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, port=5000)