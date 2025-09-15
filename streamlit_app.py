"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, timedelta

# Page config
st.set_page_config(
    page_title="Autism Prediction Dashboard",
    page_icon="🧠",
    layout="wide"
)

# Load components
@st.cache_resource
def load_model():
    predictor = AutismPredictor()
    try:
        predictor.load_model()
        return predictor
    except:
        st.error("Model not found. Please train the model first.")
        return None

@st.cache_resource
def load_db():
    return DatabaseManager()

predictor = load_model()
db_manager = load_db()

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a page", ["Screening Tool", "Analytics Dashboard", "Model Training"])

if page == "Screening Tool":
    st.title("🧠 Autism Screening Tool")
    st.write("Complete the screening questionnaire below:")
    
    # Demographics section
    st.header("Demographics")
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=25)
        gender = st.selectbox("Gender", ["Male", "Female"])
        ethnicity = st.selectbox("Ethnicity", ["White", "Asian", "Black", "Hispanic", "Other"])
    
    with col2:
        jaundice = st.selectbox("Born with jaundice", ["Yes", "No"])
        family_history = st.selectbox("Family history of autism", ["Yes", "No"])
    
    # Screening questions
    st.header("Screening Questions")
    st.write("Please answer the following questions (1 = concern, 0 = no concern):")
    
    questions = [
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
    
    scores = []
    for i, question in enumerate(questions, 1):
        score = st.selectbox(f"Q{i}: {question}", [0, 1], key=f"q{i}")
        scores.append(score)
    
    total_score = sum(scores)
    st.write(f"**Total Score: {total_score}/10**")
    
    if st.button("Predict Autism Risk", type="primary"):
        if predictor:
            # Create input data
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
            
            # Make prediction
            X_processed, _ = predictor.preprocessor.preprocess_data(input_data, fit=False)
            prediction, confidence = predictor.predict(X_processed)
            
            # Display results
            st.header("Screening Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                risk_level = "HIGH RISK" if prediction[0] == 1 else "LOW RISK"
                color = "red" if prediction[0] == 1 else "green"
                st.markdown(f"<h3 style='color: {color};'>{risk_level}</h3>", unsafe_allow_html=True)
            
            with col2:
                st.metric("Confidence", f"{confidence[0]:.1%}")
            
            with col3:
                st.metric("Total Score", f"{total_score}/10")
            
            # Save to database
            patient_id = db_manager.add_patient(age, gender, ethnicity, jaundice, family_history)
            db_manager.add_screening_result(patient_id, scores, total_score, int(prediction[0]), float(confidence[0]))
            
            if prediction[0] == 1:
                st.warning("⚠️ High risk indicated. Please consult with a healthcare professional for comprehensive evaluation.")
            else:
                st.success("✅ Low risk indicated, but continue monitoring development.")

elif page == "Analytics Dashboard":
    st.title("📊 Analytics Dashboard")
    
    # Load data
    df = db_manager.get_all_results()
    
    if df.empty:
        st.info("No data available. Complete some screenings first.")
    else:
        # Key metrics
        st.header("Key Metrics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Screenings", len(df))
        
        with col2:
            high_risk_count = len(df[df['prediction'] == 1])
            st.metric("High Risk Cases", high_risk_count)
        
        with col3:
            st.metric("Average Age", f"{df['age'].mean():.1f}")
        
        with col4:
            st.metric("Average Score", f"{df['total_score'].mean():.1f}/10")
        
        # Visualizations
        st.header("Data Visualizations")
        
        # Risk distribution
        col1, col2 = st.columns(2)
        
        with col1:
            risk_counts = df['prediction'].value_counts()
            risk_labels = ['Low Risk' if x == 0 else 'High Risk' for x in risk_counts.index]
            fig_pie = px.pie(values=risk_counts.values, names=risk_labels, 
                           title="Risk Distribution")
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_hist = px.histogram(df, x='total_score', nbins=11, 
                                  title="Distribution of Total Scores")
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Age vs Risk
        fig_scatter = px.scatter(df, x='age', y='total_score', color='prediction',
                               title="Age vs Total Score by Risk Level",
                               color_discrete_map={0: 'green', 1: 'red'})
        st.plotly_chart(fig_scatter, use_container_width=True)
        
        # Gender and Ethnicity breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            gender_risk = df.groupby(['gender', 'prediction']).size().unstack(fill_value=0)
            fig_gender = px.bar(gender_risk, title="Risk by Gender")
            st.plotly_chart(fig_gender, use_container_width=True)
        
        with col2:
            ethnicity_risk = df.groupby(['ethnicity', 'prediction']).size().unstack(fill_value=0)
            fig_ethnicity = px.bar(ethnicity_risk, title="Risk by Ethnicity")
            st.plotly_chart(fig_ethnicity, use_container_width=True)
        
        # Recent trends
        if 'created_at' in df.columns:
            df['date'] = pd.to_datetime(df['created_at']).dt.date
            daily_counts = df.groupby(['date', 'prediction']).size().unstack(fill_value=0)
            fig_trends = px.line(daily_counts, title="Daily Screening Trends")
            st.plotly_chart(fig_trends, use_container_width=True)
        
        # Detailed data table
        st.header("Recent Screenings")
        display_df = df[['age', 'gender', 'ethnicity', 'total_score', 'prediction', 'confidence', 'created_at']].copy()
        display_df['risk_level'] = display_df['prediction'].map({0: 'Low Risk', 1: 'High Risk'})
        display_df['confidence'] = (display_df['confidence'] * 100).round(1).astype(str) + '%'
        
        st.dataframe(
            display_df.drop('prediction', axis=1).head(20),
            use_container_width=True
        )

elif page == "Model Training":
    st.title("🤖 Model Training & Evaluation")
    
    st.header("Train New Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        n_samples = st.number_input("Number of synthetic samples", min_value=100, max_value=5000, value=1000)
        test_size = st.slider("Test set size", min_value=0.1, max_value=0.4, value=0.2)
    
    with col2:
        random_state = st.number_input("Random state", min_value=1, max_value=100, value=42)
    
    if st.button("Train Model", type="primary"):
        with st.spinner("Training model..."):
            # Create synthetic data
            preprocessor = DataPreprocessor()
            df = preprocessor.create_synthetic_data(n_samples)
            
            st.success(f"Generated {len(df)} samples")
            
            # Preprocess data
            X, y = preprocessor.preprocess_data(df, fit=True)
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
            
            # Train models
            model_trainer = AutismPredictor()
            model_trainer.preprocessor = preprocessor
            results = model_trainer.train_models(X_train, y_train, X_test, y_test)
            
            # Display results
            st.header("Model Performance")
            
            performance_data = []
            for name, result in results.items():
                performance_data.append({
                    'Model': name.replace('_', ' ').title(),
                    'Accuracy': f"{result['accuracy']:.4f}",
                    'CV Mean': f"{result['cv_mean']:.4f}",
                    'CV Std': f"{result['cv_std']:.4f}"
                })
            
            performance_df = pd.DataFrame(performance_data)
            st.dataframe(performance_df, use_container_width=True)
            
            # Feature importance (for tree-based models)
            if hasattr(model_trainer.best_model, 'feature_importances_'):
                st.header("Feature Importance")
                
                feature_names = ['Age', 'Gender', 'Ethnicity', 'Jaundice', 'Family_History'] + \
                              [f'Q{i}' for i in range(1, 11)] + ['Total_Score']
                
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': model_trainer.best_model.feature_importances_
                }).sort_values('Importance', ascending=True)
                
                fig_importance = px.bar(importance_df, x='Importance', y='Feature', 
                                      orientation='h', title="Feature Importance")
                st.plotly_chart(fig_importance, use_container_width=True)
            
            # Save model
            model_trainer.save_model()
            st.success("Model saved successfully!")
    
    st.header("Data Statistics")
    
    if st.button("Generate Sample Data Preview"):
        preprocessor = DataPreprocessor()
        sample_df = preprocessor.create_synthetic_data(100)
        
        st.subheader("Sample Data")
        st.dataframe(sample_df.head(), use_container_width=True)
        
        st.subheader("Data Distribution")
        col1, col2 = st.columns(2)
        
        with col1:
            fig_age = px.histogram(sample_df, x='Age', title="Age Distribution")
            st.plotly_chart(fig_age, use_container_width=True)
            
            fig_gender = px.pie(sample_df, names='Gender', title="Gender Distribution")
            st.plotly_chart(fig_gender, use_container_width=True)
        
        with col2:
            fig_score = px.histogram(sample_df, x='Total_Score', title="Score Distribution")
            st.plotly_chart(fig_score, use_container_width=True)
            
            fig_autism = px.pie(sample_df, names='Autism', title="Autism Distribution",
                              labels={0: 'No Autism', 1: 'Autism'})
            st.plotly_chart(fig_autism, use_container_width=True)

# Run the Streamlit app with: streamlit run streamlit_app.py
"""