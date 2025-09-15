# main.py - Complete Autism Prediction System Setup
import sys
import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import sqlite3
import joblib
from datetime import datetime

# ==========================================
# Database Manager Class
# ==========================================
class DatabaseManager:
    def __init__(self, db_name='autism_prediction.db'):
        self.db_name = db_name
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        # Create patients table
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
        
        # Create screening results table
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
    
    def add_patient(self, age, gender, ethnicity, jaundice, family_history):
        """Add new patient to database"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO patients (age, gender, ethnicity, jaundice, family_history)
            VALUES (?, ?, ?, ?, ?)
        ''', (age, gender, ethnicity, jaundice, family_history))
        
        patient_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return patient_id
    
    def add_screening_result(self, patient_id, scores, total_score, prediction, confidence):
        """Add screening result to database"""
        conn = sqlite3.connect(self.db_name)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO screening_results 
            (patient_id, q1_score, q2_score, q3_score, q4_score, q5_score,
             q6_score, q7_score, q8_score, q9_score, q10_score, 
             total_score, prediction, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (patient_id, *scores, total_score, prediction, confidence))
        
        conn.commit()
        conn.close()
    
    def get_all_results(self):
        """Fetch all results for analysis"""
        conn = sqlite3.connect(self.db_name)
        query = '''
            SELECT p.*, sr.* FROM patients p
            JOIN screening_results sr ON p.id = sr.patient_id
            ORDER BY sr.created_at DESC
        '''
        df = pd.read_sql_query(query, conn)
        conn.close()
        return df

# ==========================================
# Data Preprocessor Class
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
        
        # Generate Q-CHAT-10 scores (0-10 scale, higher = more likely autism)
        # Create realistic patterns where certain combinations indicate higher risk
        data = []
        
        for i in range(n_samples):
            # Base autism probability influenced by family history and other factors
            base_prob = 0.1  # 10% base rate
            if family_history[i] == 'Yes':
                base_prob += 0.3
            if jaundice[i] == 'Yes':
                base_prob += 0.1
            if ages[i] < 25:
                base_prob += 0.1
                
            is_autism = np.random.random() < base_prob
            
            # Generate Q-CHAT scores based on autism status
            if is_autism:
                # Higher scores for autism cases
                scores = np.random.binomial(1, 0.7, 10).astype(int)
            else:
                # Lower scores for non-autism cases
                scores = np.random.binomial(1, 0.2, 10).astype(int)
            
            row = {
                'Age': ages[i],
                'Gender': genders[i],
                'Ethnicity': ethnicities[i],
                'Jaundice': jaundice[i],
                'Family_History': family_history[i]
            }
            
            # Add individual question scores
            for j, score in enumerate(scores, 1):
                row[f'Q{j}'] = score
            
            row['Total_Score'] = sum(scores)
            row['Autism'] = int(is_autism)
            
            data.append(row)
        
        return pd.DataFrame(data)
    
    def preprocess_data(self, df, fit=False):
        """Preprocess data for ML model"""
        df_processed = df.copy()
        
        # Handle categorical variables
        categorical_cols = ['Gender', 'Ethnicity', 'Jaundice', 'Family_History']
        
        for col in categorical_cols:
            if fit:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df_processed[col])
            else:
                if col in self.label_encoders:
                    df_processed[col] = self.label_encoders[col].transform(df_processed[col])
        
        # Select features
        feature_cols = ['Age', 'Gender', 'Ethnicity', 'Jaundice', 'Family_History'] + \
                      [f'Q{i}' for i in range(1, 11)] + ['Total_Score']
        
        X = df_processed[feature_cols]
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_fitted = True
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, df_processed.get('Autism', None)

# ==========================================
# Autism Predictor Class
# ==========================================
class AutismPredictor:
    def __init__(self):
        self.models = {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boost': GradientBoostingClassifier(random_state=42),
            'logistic_regression': LogisticRegression(random_state=42),
            'svm': SVC(probability=True, random_state=42)
        }
        self.best_model = None
        self.best_model_name = None
        self.preprocessor = DataPreprocessor()
    
    def train_models(self, X_train, y_train, X_test, y_test):
        """Train multiple models and select the best one"""
        results = {}
        
        for name, model in self.models.items():
            print(f"Training {name}...")
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            cv_scores = cross_val_score(model, X_train, y_train, cv=5)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  CV Score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Select best model based on CV score
        best_name = max(results.keys(), key=lambda k: results[k]['cv_mean'])
        self.best_model = results[best_name]['model']
        self.best_model_name = best_name
        
        print(f"\n🏆 Best model: {best_name}")
        return results
    
    def predict(self, X):
        """Make predictions using the best model"""
        if self.best_model is None:
            raise ValueError("Model not trained yet!")
        
        predictions = self.best_model.predict(X)
        probabilities = self.best_model.predict_proba(X)[:, 1]
        
        return predictions, probabilities
    
    def save_model(self, filepath='autism_model.joblib'):
        """Save trained model and preprocessor"""
        if self.best_model is None:
            raise ValueError("No model to save!")
        
        model_data = {
            'model': self.best_model,
            'model_name': self.best_model_name,
            'preprocessor': self.preprocessor
        }
        joblib.dump(model_data, filepath)
    
    def load_model(self, filepath='autism_model.joblib'):
        """Load trained model and preprocessor"""
        model_data = joblib.load(filepath)
        self.best_model = model_data['model']
        self.best_model_name = model_data['model_name']
        self.preprocessor = model_data['preprocessor']

# ==========================================
# Main Function
# ==========================================
def main():
    """Main function to train and evaluate the autism prediction model"""
    print("🧠 Autism Prediction ML System")
    print("=" * 50)
    
    # Create synthetic training data
    print("📊 Creating synthetic training data...")
    preprocessor = DataPreprocessor()
    df = preprocessor.create_synthetic_data(1000)
    print(f"✅ Generated {len(df)} training samples")
    
    # Display data statistics
    print("\n📈 Data Statistics:")
    print(f"   - Age range: {df['Age'].min()} - {df['Age'].max()}")
    print(f"   - Gender distribution: {dict(df['Gender'].value_counts())}")
    print(f"   - Autism cases: {df['Autism'].sum()} ({df['Autism'].mean()*100:.1f}%)")
    print(f"   - Average score: {df['Total_Score'].mean():.2f}")
    
    # Preprocess data
    print("\n🔄 Preprocessing data...")
    X, y = preprocessor.preprocess_data(df, fit=True)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print(f"✅ Training set: {len(X_train)}, Test set: {len(X_test)}")
    
    # Train models
    print("\n🤖 Training machine learning models...")
    predictor = AutismPredictor()
    predictor.preprocessor = preprocessor
    results = predictor.train_models(X_train, y_train, X_test, y_test)
    
    # Save model
    print("\n💾 Saving trained model...")
    predictor.save_model()
    print("✅ Model saved as 'autism_model.joblib'")
    
    # Initialize database
    print("\n🗄️ Initializing database...")
    db_manager = DatabaseManager()
    print("✅ Database initialized")
    
    print("\n🎉 Setup complete!")
    print("\nNext steps:")
    print("1. Run Flask app: python flask_app.py")
    print("2. Run Streamlit app: streamlit run streamlit_app.py")
    print("3. Access web interface at: http://localhost:5000")
    
    # Test the model with a sample prediction
    print("\n🧪 Testing model with sample data...")
    sample_data = pd.DataFrame({
        'Age': [30],
        'Gender': ['Male'],
        'Ethnicity': ['White'],
        'Jaundice': ['No'],
        'Family_History': ['Yes'],
        'Q1': [1], 'Q2': [1], 'Q3': [0], 'Q4': [1], 'Q5': [1],
        'Q6': [0], 'Q7': [1], 'Q8': [0], 'Q9': [1], 'Q10': [1],
        'Total_Score': [7]
    })
    
    X_sample, _ = predictor.preprocessor.preprocess_data(sample_data, fit=False)
    prediction, confidence = predictor.predict(X_sample)
    
    print(f"Sample prediction: {'High Risk' if prediction[0] == 1 else 'Low Risk'}")
    print(f"Confidence: {confidence[0]:.2%}")

if __name__ == "__main__":
    main()