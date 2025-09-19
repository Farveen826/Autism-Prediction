# flask_app.py - Production Ready Flask Web Application for Autism Screening
import os
from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
import joblib
import sqlite3
from datetime import datetime
from sklearn.preprocessing import LabelEncoder, StandardScaler

app = Flask(__name__)

# Production configuration
app.config['DEBUG'] = False
app.config['TESTING'] = False

# ==========================================
# Define Required Classes
# ==========================================
class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.is_fitted = False
    
    def create_synthetic_data(self, n_samples=1000):
        """Create synthetic autism screening data for training"""
        np.random.seed(42)
        
        # Generate demographic data
        ages = np.random.randint(18, 65, n_samples)
        genders = np.random.choice(['Male', 'Female'], n_samples)
        ethnicities = np.random.choice(['White', 'Asian', 'Black', 'Hispanic', 'Other'], n_samples)
        jaundice = np.random.choice(['Yes', 'No'], n_samples, p=[0.1, 0.9])
        family_history = np.random.choice(['Yes', 'No'], n_samples, p=[0.2, 0.8])
        
        data = []
        
        for i in range(n_samples):
            base_prob = 0.1
            if family_history[i] == 'Yes':
                base_prob += 0.3
            if jaundice[i] == 'Yes':
                base_prob += 0.1
            if ages[i] < 25:
                base_prob += 0.1
                
            is_autism = np.random.random() < base_prob
            
            if is_autism:
                scores = np.random.binomial(1, 0.7, 10).astype(int)
            else:
                scores = np.random.binomial(1, 0.2, 10).astype(int)
            
            row = {
                'Age': ages[i],
                'Gender': genders[i],
                'Ethnicity': ethnicities[i],
                'Jaundice': jaundice[i],
                'Family_History': family_history[i]
            }
            
            for j, score in enumerate(scores, 1):
                row[f'Q{j}'] = score
            
            row['Total_Score'] = sum(scores)
            row['Autism'] = int(is_autism)
            
            data.append(row)
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df, fit=False):
        """Preprocess data for ML model"""
        df_processed = df.copy()
        
        categorical_cols = ['Gender', 'Ethnicity', 'Jaundice', 'Family_History']
        
        for col in categorical_cols:
            if fit:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col])
            else:
                if col in self.label_encoders:
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col])
        
        feature_cols = ['Age', 'Gender', 'Ethnicity', 'Jaundice', 'Family_History'] + \
                      [f'Q{i}' for i in range(1, 11)] + ['Total_Score']
        
        X = df_processed[feature_cols]
        
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, df_processed.get('Autism', None)

# ==========================================
# Global Variables and Model Loading
# ==========================================
model_data = None
trained_model = None
trained_preprocessor = None

def load_model():
    """Load the trained model and preprocessor"""
    global model_data, trained_model, trained_preprocessor
    
    try:
        model_data = joblib.load('autism_model.joblib')
        trained_model = model_data['model']
        trained_preprocessor = model_data['preprocessor']
        print("✅ Model loaded successfully for production!")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("Creating fallback model...")
        
        # Create fallback model for production
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split
        
        # Create and train a simple model
        preprocessor = DataPreprocessor()
        df = preprocessor.create_synthetic_data(1000)
        X, y = preprocessor.preprocess_data(df, fit=True)
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = RandomForestClassifier(n_estimators=50, random_state=42)
        model.fit(X_train, y_train)
        
        trained_model = model
        trained_preprocessor = preprocessor
        
        print("✅ Fallback model created successfully!")
        return True

def ensure_model_loaded():
    """Ensure model is loaded"""
    global trained_model, trained_preprocessor
    
    if trained_model is None or trained_preprocessor is None:
        return load_model()
    return True

# Initialize database for production
def init_database():
    """Initialize database with required tables"""
    conn = sqlite3.connect('autism_prediction.db')
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS patients (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            age INTEGER,
            gender TEXT,
            ethnicity TEXT,
            jaundice TEXT,
            family_history TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS screening_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id INTEGER,
            q1_score INTEGER,
            q2_score INTEGER,
            q3_score INTEGER,
            q4_score INTEGER,
            q5_score INTEGER,
            q6_score INTEGER,
            q7_score INTEGER,
            q8_score INTEGER,
            q9_score INTEGER,
            q10_score INTEGER,
            total_score INTEGER,
            prediction INTEGER,
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (patient_id) REFERENCES patients (id)
        )
    ''')
    
    conn.commit()
    conn.close()

# HTML template (same as before but with production optimizations)
HTML_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Autism Prediction System</title>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <meta name="description" content="AI-powered autism screening and risk assessment tool using machine learning">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .container {
            max-width: 900px;
            margin: 0 auto;
            background: white;
            border-radius: 20px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.1);
            overflow: hidden;
        }
        
        .header {
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
            color: white;
            padding: 30px;
            text-align: center;
        }
        
        .header h1 {
            font-size: 2.5em;
            margin-bottom: 10px;
            font-weight: 300;
        }
        
        .header p {
            font-size: 1.1em;
            opacity: 0.9;
        }
        
        .content {
            padding: 40px;
        }
        
        .form-section {
            margin-bottom: 30px;
        }
        
        .section-title {
            font-size: 1.4em;
            color: #333;
            margin-bottom: 20px;
            padding-bottom: 10px;
            border-bottom: 2px solid #f0f0f0;
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 20px;
        }
        
        .form-group {
            margin-bottom: 20px;
        }
        
        label {
            display: block;
            margin-bottom: 8px;
            font-weight: 600;
            color: #555;
        }
        
        input, select {
            width: 100%;
            padding: 12px 16px;
            border: 2px solid #e1e1e1;
            border-radius: 10px;
            font-size: 16px;
            transition: all 0.3s ease;
        }
        
        input:focus, select:focus {
            outline: none;
            border-color: #4facfe;
            box-shadow: 0 0 0 3px rgba(79, 172, 254, 0.1);
        }
        
        .questions-section {
            background: #f8f9ff;
            padding: 30px;
            border-radius: 15px;
            margin: 30px 0;
        }
        
        .question-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 20px;
        }
        
        .question {
            background: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        }
        
        .question label {
            font-size: 0.95em;
            line-height: 1.4;
            margin-bottom: 12px;
            color: #333;
        }
        
        .submit-btn {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 16px 40px;
            border: none;
            border-radius: 50px;
            font-size: 18px;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s ease;
            display: block;
            margin: 30px auto;
            min-width: 200px;
        }
        
        .submit-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.3);
        }
        
        .submit-btn:disabled {
            opacity: 0.6;
            cursor: not-allowed;
            transform: none;
        }
        
        .result {
            margin-top: 30px;
            padding: 30px;
            border-radius: 15px;
            text-align: center;
            animation: fadeIn 0.5s ease-in;
        }
        
        .high-risk {
            background: linear-gradient(135deg, #ff6b6b, #ff8e8e);
            color: white;
        }
        
        .low-risk {
            background: linear-gradient(135deg, #51cf66, #69db7c);
            color: white;
        }
        
        .result h3 {
            font-size: 2em;
            margin-bottom: 15px;
        }
        
        .result-details {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }
        
        .result-item {
            background: rgba(255,255,255,0.2);
            padding: 15px;
            border-radius: 10px;
        }
        
        .result-item strong {
            display: block;
            font-size: 1.1em;
            margin-bottom: 5px;
        }
        
        .loading {
            text-align: center;
            padding: 20px;
            color: #666;
        }
        
        .spinner {
            border: 3px solid #f3f3f3;
            border-top: 3px solid #4facfe;
            border-radius: 50%;
            width: 30px;
            height: 30px;
            animation: spin 1s linear infinite;
            margin: 0 auto 10px;
        }
        
        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .disclaimer {
            background: #fff3cd;
            border: 1px solid #ffeaa7;
            color: #856404;
            padding: 20px;
            border-radius: 10px;
            margin-top: 30px;
            font-size: 0.9em;
            line-height: 1.5;
        }
        
        .footer {
            background: #f8f9fa;
            padding: 20px;
            text-align: center;
            color: #666;
            font-size: 0.9em;
        }
        
        @media (max-width: 768px) {
            .container {
                margin: 10px;
                border-radius: 15px;
            }
            
            .content {
                padding: 20px;
            }
            
            .form-grid, .question-grid {
                grid-template-columns: 1fr;
            }
            
            .header h1 {
                font-size: 2em;
            }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🧠 Autism Screening System</h1>
            <p>AI-Powered Early Detection and Risk Assessment</p>
        </div>
        
        <div class="content">
            <form id="screeningForm">
                <div class="form-section">
                    <h2 class="section-title">📋 Personal Information</h2>
                    <div class="form-grid">
                        <div class="form-group">
                            <label for="age">Age *</label>
                            <input type="number" id="age" name="age" min="18" max="100" required placeholder="Enter age">
                        </div>
                        
                        <div class="form-group">
                            <label for="gender">Gender *</label>
                            <select id="gender" name="gender" required>
                                <option value="">Select Gender</option>
                                <option value="Male">Male</option>
                                <option value="Female">Female</option>
                            </select>
                        </div>
                        
                        <div class="form-group">
                            <label for="ethnicity">Ethnicity *</label>
                            <select id="ethnicity" name="ethnicity" required>
                                <option value="">Select Ethnicity</option>
                                <option value="White">White</option>
                                <option value="Asian">Asian</option>
                                <option value="Black">Black</option>
                                <option value="Hispanic">Hispanic</option>
                                <option value="Other">Other</option>
                            </select>
                        </div>
                        
                        <div class="form-group">
                            <label for="jaundice">Born with jaundice *</label>
                            <select id="jaundice" name="jaundice" required>
                                <option value="">Select</option>
                                <option value="Yes">Yes</option>
                                <option value="No">No</option>
                            </select>
                        </div>
                        
                        <div class="form-group">
                            <label for="family_history">Family history of autism *</label>
                            <select id="family_history" name="family_history" required>
                                <option value="">Select</option>
                                <option value="Yes">Yes</option>
                                <option value="No">No</option>
                            </select>
                        </div>
                    </div>
                </div>
                
                <div class="form-section">
                    <h2 class="section-title">🧩 Screening Questions (Q-CHAT-10)</h2>
                    <p style="margin-bottom: 20px; color: #666;">Please answer the following behavioral questions. Select the response that best describes the person being screened.</p>
                    
                    <div class="questions-section">
                        <div class="question-grid">
                            <div class="question">
                                <label>Q1: Does the person look at you when you call their name?</label>
                                <select name="q1" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, usually</option>
                                    <option value="1">No, rarely or never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q2: How easy is it to get eye contact with this person?</label>
                                <select name="q2" required>
                                    <option value="">Select</option>
                                    <option value="0">Very easy</option>
                                    <option value="1">Quite difficult</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q3: Does the person point to indicate that they want something?</label>
                                <select name="q3" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, many times a day</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q4: Does the person point to share interest with you?</label>
                                <select name="q4" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, many times a day</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q5: Does the person pretend (e.g., care for dolls, talk on phone)?</label>
                                <select name="q5" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, several times a day</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q6: Does the person follow where you're looking?</label>
                                <select name="q6" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, often</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q7: If you're upset, does the person show signs of wanting to comfort you?</label>
                                <select name="q7" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, usually</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q8: Would you describe the person's first words as normal?</label>
                                <select name="q8" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, very typical</option>
                                    <option value="1">No, quite unusual</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q9: Does the person use simple gestures (e.g., wave goodbye)?</label>
                                <select name="q9" required>
                                    <option value="">Select</option>
                                    <option value="0">Yes, many</option>
                                    <option value="1">No, never</option>
                                </select>
                            </div>
                            
                            <div class="question">
                                <label>Q10: Does the person stare at nothing with no apparent purpose?</label>
                                <select name="q10" required>
                                    <option value="">Select</option>
                                    <option value="0">No, never</option>
                                    <option value="1">Yes, often</option>
                                </select>
                            </div>
                        </div>
                    </div>
                </div>
                
                <button type="submit" class="submit-btn">
                    🔍 Analyze Risk Level
                </button>
            </form>
            
            <div id="result" style="display: none;"></div>
            
            <div class="disclaimer">
                <strong>⚠️ Important Disclaimer:</strong><br>
                This screening tool is for educational and research purposes only. It is not a diagnostic tool and should not replace professional medical evaluation. If concerns are identified, please consult with a qualified healthcare professional or autism specialist for comprehensive assessment.
            </div>
        </div>
        
        <div class="footer">
            <p>© 2025 Autism Prediction ML System | Powered by Machine Learning | Educational Use Only</p>
        </div>
    </div>
    
    <script>
        document.getElementById('screeningForm').addEventListener('submit', async (e) => {
            e.preventDefault();
            
            const formData = new FormData(e.target);
            const data = Object.fromEntries(formData);
            
            const resultDiv = document.getElementById('result');
            resultDiv.innerHTML = `
                <div class="loading">
                    <div class="spinner"></div>
                    <p>Analyzing responses with AI model...</p>
                </div>
            `;
            resultDiv.style.display = 'block';
            
            const submitBtn = document.querySelector('.submit-btn');
            submitBtn.disabled = true;
            submitBtn.textContent = 'Processing...';
            
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(data)
                });
                
                const result = await response.json();
                
                if (result.error) {
                    throw new Error(result.error);
                }
                
                const riskClass = result.prediction === 1 ? 'high-risk' : 'low-risk';
                const riskText = result.prediction === 1 ? 'HIGH RISK DETECTED' : 'LOW RISK';
                const riskIcon = result.prediction === 1 ? '⚠️' : '✅';
                
                const recommendation = result.prediction === 1 ? 
                    'We recommend consulting with a healthcare professional for comprehensive evaluation and assessment.' : 
                    'Low risk indicated based on current responses. Continue monitoring development and consult a professional if concerns arise.';
                
                resultDiv.innerHTML = `
                    <div class="result ${riskClass}">
                        <h3>${riskIcon} ${riskText}</h3>
                        <div class="result-details">
                            <div class="result-item">
                                <strong>Confidence Level</strong>
                                ${(result.confidence * 100).toFixed(1)}%
                            </div>
                            <div class="result-item">
                                <strong>Q-CHAT Score</strong>
                                ${result.total_score}/10
                            </div>
                            <div class="result-item">
                                <strong>Assessment ID</strong>
                                #${result.patient_id}
                            </div>
                        </div>
                        <p style="margin-top: 20px; font-size: 1.1em; line-height: 1.5;">
                            <strong>Recommendation:</strong><br>
                            ${recommendation}
                        </p>
                    </div>
                `;
                
            } catch (error) {
                console.error('Error:', error);
                resultDiv.innerHTML = `
                    <div class="result" style="background: #ff6b6b; color: white;">
                        <h3>⚠️ Error</h3>
                        <p>An error occurred while processing your request. Please check your inputs and try again.</p>
                        <p style="font-size: 0.9em; opacity: 0.8; margin-top: 10px;">Error: ${error.message}</p>
                    </div>
                `;
            } finally {
                submitBtn.disabled = false;
                submitBtn.textContent = '🔍 Analyze Risk Level';
            }
        });
    </script>
</body>
</html>
"""

# ==========================================
# Flask Routes
# ==========================================
@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if not ensure_model_loaded():
            return jsonify({'error': 'Model not available'}), 500
        
        data = request.json
        
        age = int(data['age'])
        gender = data['gender']
        ethnicity = data['ethnicity']
        jaundice = data['jaundice']
        family_history = data['family_history']
        
        scores = []
        for i in range(1, 11):
            scores.append(int(data[f'q{i}']))
        
        total_score = sum(scores)
        
        input_data = pd.DataFrame({
            'Age': [age],
            'Gender': [gender],
            'Ethnicity': [ethnicity],
            'Jaundice': [jaundice],
            'Family_History': [family_history],
            'Q1': [scores[0]], 'Q2': [scores[1]], 'Q3': [scores[2]], 'Q4': [scores[3]], 'Q5': [scores[4]],
            'Q6': [scores[5]], 'Q7': [scores[6]], 'Q8': [scores[7]], 'Q9': [scores[8]], 'Q10': [scores[9]],
            'Total_Score': [total_score]
        })
        
        X_processed, _ = trained_preprocessor.preprocess_data(input_data, fit=False)
        
        prediction = trained_model.predict(X_processed)
        confidence = trained_model.predict_proba(X_processed)[:, 1]
        
        patient_id = add_to_database(age, gender, ethnicity, jaundice, family_history, 
                                   scores, total_score, int(prediction[0]), float(confidence[0]))
        
        return jsonify({
            'prediction': int(prediction[0]),
            'confidence': float(confidence[0]),
            'total_score': total_score,
            'patient_id': patient_id if patient_id else 'N/A'
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def add_to_database(age, gender, ethnicity, jaundice, family_history, scores, total_score, prediction, confidence):
    """Add screening result to database"""
    try:
        conn = sqlite3.connect('autism_prediction.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO patients (age, gender, ethnicity, jaundice, family_history)
            VALUES (?, ?, ?, ?, ?)
        ''', (age, gender, ethnicity, jaundice, family_history))
        
        patient_id = cursor.lastrowid
        
        cursor.execute('''
            INSERT INTO screening_results 
            (patient_id, q1_score, q2_score, q3_score, q4_score, q5_score,
             q6_score, q7_score, q8_score, q9_score, q10_score, 
             total_score, prediction, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (patient_id, *scores, total_score, prediction, confidence))
        
        conn.commit()
        conn.close()
        return patient_id
        
    except Exception as e:
        return None

@app.route('/api/stats')
def get_stats():
    """Get statistics from database"""
    try:
        conn = sqlite3.connect('autism_prediction.db')
        df = pd.read_sql_query('''
            SELECT p.*, sr.* FROM patients p
            JOIN screening_results sr ON p.id = sr.patient_id
            ORDER BY sr.created_at DESC
        ''', conn)
        conn.close()
        
        if df.empty:
            return jsonify({'message': 'No data available'})
        
        stats = {
            'total_screenings': len(df),
            'high_risk_count': len(df[df['prediction'] == 1]),
            'low_risk_count': len(df[df['prediction'] == 0]),
            'average_age': round(df['age'].mean(), 1),
            'average_score': round(df['total_score'].mean(), 1),
            'high_risk_percentage': round(len(df[df['prediction'] == 1]) / len(df) * 100, 1)
        }
        
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint for Heroku"""
    return jsonify({'status': 'healthy', 'model_loaded': trained_model is not None})

# ==========================================
# Application Startup
# ==========================================
if __name__ == '__main__':
    print("🚀 Starting Autism Prediction System...")
    
    # Initialize database
    init_database()
    
    # Load model
    load_model()
    
    # Get port from environment variable (Heroku requirement)
    port = int(os.environ.get('PORT', 5000))
    
    print(f"🌍 Running on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)