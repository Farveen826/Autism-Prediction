import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime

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
