import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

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