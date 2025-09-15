import os

class Config:
    """Configuration settings for the autism prediction system"""
    
    # Database settings
    DATABASE_NAME = 'autism_prediction.db'
    
    # Model settings
    MODEL_PATH = 'autism_model.joblib'
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    
    # Flask settings
    FLASK_HOST = '127.0.0.1'
    FLASK_PORT = 5000
    FLASK_DEBUG = True
    
    # Streamlit settings
    STREAMLIT_PORT = 8501
    
    # Data generation settings
    DEFAULT_SAMPLES = 1000
    
    # Q-CHAT questions
    QCHAT_QUESTIONS = [
        "Does your child look at you when you call their name?",
        "How easy is it for you to get eye contact with your child?",
        "Does your child point to indicate that they want something?",
        "Does your child point to share interest with you?",
        "Does your child pretend (e.g., care for dolls, talk on phone)?",
        "Does your child follow where you're looking?",
        "If you're upset, does your child show signs of wanting to comfort you?",
        "Would you describe your child's first words as normal?",
        "Does your child use simple gestures?",
        "Does your child stare at nothing with no apparent purpose?"
    ]
    
    # Risk thresholds
    HIGH_RISK_THRESHOLD = 0.5
    CONFIDENCE_THRESHOLD = 0.7
    
    # Feature columns
    DEMOGRAPHIC_FEATURES = ['Age', 'Gender', 'Ethnicity', 'Jaundice', 'Family_History']
    QCHAT_FEATURES = [f'Q{i}' for i in range(1, 11)]
    ADDITIONAL_FEATURES = ['Total_Score']
    
    ALL_FEATURES = DEMOGRAPHIC_FEATURES + QCHAT_FEATURES + ADDITIONAL_FEATURES
