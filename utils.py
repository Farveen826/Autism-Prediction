import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

class ModelEvaluator:
    """Utility class for model evaluation and visualization"""
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, labels=['No Autism', 'Autism']):
        """Plot confusion matrix"""
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.show()
    
    @staticmethod
    def plot_roc_curve(y_true, y_scores):
        """Plot ROC curve"""
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.show()
    
    @staticmethod
    def generate_detailed_report(y_true, y_pred, y_scores):
        """Generate detailed classification report"""
        print("🔍 Detailed Classification Report")
        print("=" * 50)
        print(classification_report(y_true, y_pred, 
                                  target_names=['No Autism', 'Autism']))
        
        # Additional metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        sensitivity = tp / (tp + fn)
        specificity = tn / (tn + fp)
        ppv = tp / (tp + fp)
        npv = tn / (tn + fn)
        
        print(f"\nAdditional Metrics:")
        print(f"Sensitivity (Recall): {sensitivity:.4f}")
        print(f"Specificity: {specificity:.4f}")
        print(f"Positive Predictive Value: {ppv:.4f}")
        print(f"Negative Predictive Value: {npv:.4f}")
        
        # AUC
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        print(f"AUC-ROC: {roc_auc:.4f}")

class DataAnalyzer:
    """Utility class for data analysis and visualization"""
    
    @staticmethod
    def analyze_features(df):
        """Analyze feature distributions and correlations"""
        print("📊 Feature Analysis")
        print("=" * 30)
        
        # Basic statistics
        print("Basic Statistics:")
        print(df.describe())
        
        # Correlation with target
        if 'Autism' in df.columns:
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            correlations = df[numeric_cols].corr()['Autism'].abs().sort_values(ascending=False)
            
            print(f"\nCorrelations with Autism diagnosis:")
            for feature, corr in correlations.items():
                if feature != 'Autism':
                    print(f"  {feature}: {corr:.4f}")
    
    @staticmethod
    def plot_feature_distributions(df):
        """Plot distributions of key features"""
        numeric_cols = ['Age', 'Total_Score'] + [f'Q{i}' for i in range(1, 11)]
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, col in enumerate(numeric_cols[:4]):
            if col in df.columns:
                if 'Autism' in df.columns:
                    for autism_status in [0, 1]:
                        subset = df[df['Autism'] == autism_status]
                        label = 'No Autism' if autism_status == 0 else 'Autism'
                        axes[i].hist(subset[col], alpha=0.7, label=label, bins=20)
                else:
                    axes[i].hist(df[col], bins=20)
                
                axes[i].set_title(f'{col} Distribution')
                axes[i].set_xlabel(col)
                axes[i].set_ylabel('Frequency')
                if 'Autism' in df.columns:
                    axes[i].legend()
        
        plt.tight_layout()
        plt.show()
