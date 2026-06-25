import os
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)

# Global variables to hold models and metrics
models = {}
metrics_report = {}
best_model_name = ""

def init_ml_pipeline():
    global models, metrics_report, best_model_name
    
    # 1. Load data
    csv_path = os.path.join('dataset', 'water_quality_dataset.csv')
    if not os.path.exists(csv_path):
        # Fallback dummy data generation if file is missing
        np.random.seed(42)
        n_samples = 200
        data = {
            'pH': np.random.uniform(5.5, 8.5, n_samples),
            'turbidity': np.random.uniform(0.5, 5.0, n_samples),
            'dissolved_oxygen': np.random.uniform(4.0, 11.0, n_samples),
            'conductivity': np.random.uniform(200, 800, n_samples),
            'nitrates': np.random.uniform(5.0, 45.0, n_samples),
        }
        df = pd.DataFrame(data)
        # Logical rule for safe water quality
        df['water_quality'] = ((df['pH'].between(6.5, 8.5)) & 
                               (df['turbidity'] < 3.0) & 
                               (df['dissolved_oxygen'] > 6.0)).astype(int)
        os.makedirs('dataset', exist_ok=True)
        df.to_csv(csv_path, index=False)
    else:
        df = pd.read_csv(csv_path)

    # 2. Preprocessing
    X = df[['pH', 'turbidity', 'dissolved_oxygen', 'conductivity', 'nitrates']]
    y = df['water_quality']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Train 3 Models
    candidate_models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42)
    }

    best_score = -1
    for name, model in candidate_models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        
        metrics_report[name] = {
            'accuracy': round(acc, 3),
            'precision': round(prec, 3),
            'recall': round(rec, 3),
            'f1_score': round(f1, 3)
        }
        models[name] = model
        
        if acc > best_score:
            best_score = acc
            best_model_name = name

# Initialize pipeline before handling requests
init_ml_pipeline()

@app.route('/')
def home():
    return render_template('index.html', metrics=metrics_report, best_model=best_model_name)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Retrieve form data
        features = [
            float(request.form['pH']),
            float(request.form['turbidity']),
            float(request.form['dissolved_oxygen']),
            float(request.form['conductivity']),
            float(request.form['nitrates'])
        ]
        
        # Use the best trained model for execution
        model = models[best_model_name]
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0] if hasattr(model, "predict_proba") else [0, 0]
        
        result = "Potable (Safe)" if prediction == 1 else "Non-Potable (Unsafe)"
        confidence = round(probability[prediction] * 100, 2) if hasattr(model, "predict_proba") else "N/A"
        
        return jsonify({
            'status': 'success',
            'prediction': result,
            'confidence': f"{confidence}%",
            'model_used': best_model_name
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    app.run(debug=True)