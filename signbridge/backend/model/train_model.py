import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

class GestureTrainer:
    """
    Train a Random Forest classifier for gesture recognition
    Random Forest is well-suited for numerical landmark data 
    """
    
    def __init__(self, data_path='../data_collection/dataset/gesture_data.csv', 
                 model_path='gesture_model.pkl',
                 label_path='keypoint_classifier_label.csv'):
        
        self.data_path = Path(__file__).parent / data_path
        self.model_path = Path(__file__).parent / model_path
        self.label_path = Path(__file__).parent / label_path
        self.model = None
        self.label_encoder = None
        
    def load_data(self):
        """Load and prepare the dataset"""
        print(f"Loading data from {self.data_path}")
        df = pd.read_csv(self.data_path)
        
        # Separate features and labels
        X = df.drop('label', axis=1).values
        y = df['label'].values
        
        print(f"Dataset shape: {df.shape}")
        print(f"Unique labels: {np.unique(y)}")
        print(f"Samples per class:\n{df['label'].value_counts()}")
        
        return X, y
    
    def train(self, test_size=0.2, random_state=42):
        """
        Train Random Forest classifier
        
        Args:
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
        """
        # Load data
        X, y = self.load_data()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining samples: {len(X_train)}")
        print(f"Testing samples: {len(X_test)}")
        
        # Create and train model
        print("\nTraining Random Forest Classifier...")
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            random_state=random_state,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"\n✓ Model trained successfully!")
        print(f"Accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Feature importance
        feature_importance = self.model.feature_importances_
        print(f"\nTop 5 most important features: {np.argsort(feature_importance)[-5:]}")
        
        return accuracy
    
    def save_model(self):
        """Save trained model and labels"""
        # Save model
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"✓ Model saved to {self.model_path}")
        
        # Save unique labels
        unique_labels = pd.read_csv(self.data_path)['label'].unique()
        label_df = pd.DataFrame({'label': unique_labels})
        label_df.to_csv(self.label_path, index=False)
        print(f"✓ Labels saved to {self.label_path}")
        
    def plot_confusion_matrix(self, X_test, y_test):
        """Plot confusion matrix for model evaluation"""
        y_pred = self.model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig(Path(__file__).parent / 'confusion_matrix.png')
        plt.show()

def main():
    parser = argparse.ArgumentParser(description='Train gesture recognition model')
    parser.add_argument('--data', type=str, 
                       default='../data_collection/dataset/gesture_data.csv',
                       help='Path to dataset CSV')
    args = parser.parse_args()
    
    trainer = GestureTrainer(data_path=args.data)
    trainer.train()
    trainer.save_model()

if __name__ == "__main__":
    main()
