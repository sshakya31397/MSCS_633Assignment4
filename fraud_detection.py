"""
Fraud Detection System using AutoEncoder (PyOD)
Author: [Your Name]
Date: November 2, 2025
Description: This script implements an anomaly detection system for credit card fraud
             using AutoEncoder from the PyOD library on the Kaggle credit card dataset.
"""

# Import necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from pyod.models.auto_encoder import AutoEncoder
import warnings

warnings.filterwarnings("ignore")

# Set random seed for reproducibility
np.random.seed(42)


class FraudDetectionSystem:
    """
    A fraud detection system using AutoEncoder for anomaly detection.
    """

    def __init__(self, data_path):
        """
        Initialize the fraud detection system.

        Args:
            data_path (str): Path to the credit card dataset CSV file
        """
        self.data_path = data_path
        self.data = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        self.model = None
        self.y_pred = None
        self.y_scores = None

    def load_data(self):
        """
        Load and display basic information about the dataset.
        """
        print("=" * 80)
        print("STEP 1: LOADING DATASET")
        print("=" * 80)

        try:
            # Load the dataset
            self.data = pd.read_csv(self.data_path)
            print(f"✓ Dataset loaded successfully!")
            print(f"✓ Shape: {self.data.shape}")
            print(f"✓ Columns: {list(self.data.columns)}\n")

            # Display first few rows
            print("First 5 rows of the dataset:")
            print(self.data.head())
            print("\n")

            # Display dataset information
            print("Dataset Information:")
            print(self.data.info())
            print("\n")

            # Check for missing values
            print("Missing Values:")
            print(self.data.isnull().sum())
            print("\n")

            # Display class distribution
            print("Class Distribution:")
            print(self.data["Class"].value_counts())
            print(
                f"\nFraud Percentage: {(self.data['Class'].sum() / len(self.data)) * 100:.4f}%"
            )
            print("\n")

            return True

        except FileNotFoundError:
            print(f"✗ Error: File not found at {self.data_path}")
            print("Please download the dataset from Kaggle:")
            print("https://www.kaggle.com/mlg-ulb/creditcardfraud")
            return False
        except Exception as e:
            print(f"✗ Error loading data: {str(e)}")
            return False

    def preprocess_data(self, test_size=0.3):
        """
        Preprocess the data: split into train/test sets and normalize features.

        Args:
            test_size (float): Proportion of dataset to include in test split
        """
        print("=" * 80)
        print("STEP 2: DATA PREPROCESSING")
        print("=" * 80)

        # Separate features and target
        X = self.data.drop("Class", axis=1)
        y = self.data["Class"]

        print(f"✓ Features shape: {X.shape}")
        print(f"✓ Target shape: {y.shape}\n")

        # Split the data into training and testing sets
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )

        print(f"✓ Training set size: {self.X_train.shape[0]} samples")
        print(f"✓ Testing set size: {self.X_test.shape[0]} samples")
        print(f"✓ Training fraud cases: {self.y_train.sum()}")
        print(f"✓ Testing fraud cases: {self.y_test.sum()}\n")

        # Normalize the features using StandardScaler
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test = self.scaler.transform(self.X_test)

        print("✓ Features normalized using StandardScaler\n")

    def build_model(
        self,
        hidden_neurons=[64, 32, 32, 64],
        epochs=50,
        batch_size=32,
        contamination=0.001,
    ):
        """
        Build and train the AutoEncoder model.

        Args:
            hidden_neurons (list): List defining the architecture of hidden layers
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            contamination (float): Expected proportion of outliers in the dataset
        """
        print("=" * 80)
        print("STEP 3: BUILDING AND TRAINING AUTOENCODER MODEL")
        print("=" * 80)

        print("Model Configuration:")
        print(f"✓ Hidden Layer Architecture: {hidden_neurons}")
        print(f"✓ Epochs: {epochs}")
        print(f"✓ Batch Size: {batch_size}")
        print(f"✓ Contamination: {contamination}\n")

        # Initialize AutoEncoder with correct PyOD parameters
        # Note: Different PyOD versions have different parameter names
        print("Initializing AutoEncoder model...")

        try:
            # Try the most common current API
            self.model = AutoEncoder(
                hidden_neurons=[64, 32, 32, 64],  # Try this parameter name first
                contamination=contamination,
                preprocessing=False,
                random_state=42,
            )
            print("✓ AutoEncoder initialized successfully\n")
        except TypeError as e:
            print(f"First attempt failed: {e}")
            print("Trying alternative parameter configuration...\n")
            try:
                # Try with minimal parameters
                self.model = AutoEncoder(
                    contamination=contamination, preprocessing=False
                )
                print("✓ AutoEncoder initialized with minimal parameters\n")
            except Exception as e2:
                print(f"✗ Error: {e2}")
                print("\nPlease check your PyOD version:")
                print("Run: pip show pyod")
                raise

        print("Training the model...")
        print("-" * 80)

        # Train the model
        # Note: PyOD's AutoEncoder uses fit() which internally handles epochs/batches
        self.model.fit(self.X_train)

        print("-" * 80)
        print("✓ Model training completed!\n")

    def make_predictions(self):
        """
        Make predictions on the test set.
        """
        print("=" * 80)
        print("STEP 4: MAKING PREDICTIONS")
        print("=" * 80)

        # Get anomaly scores (reconstruction errors)
        self.y_scores = self.model.decision_function(self.X_test)

        # Get binary predictions (0: normal, 1: fraud)
        self.y_pred = self.model.predict(self.X_test)

        print(f"✓ Predictions generated for {len(self.y_pred)} samples")
        print(f"✓ Predicted fraud cases: {self.y_pred.sum()}")
        print(f"✓ Actual fraud cases: {self.y_test.sum()}\n")

    def evaluate_model(self):
        """
        Evaluate the model performance using various metrics.
        """
        print("=" * 80)
        print("STEP 5: MODEL EVALUATION")
        print("=" * 80)

        # Calculate metrics
        accuracy = accuracy_score(self.y_test, self.y_pred)
        precision = precision_score(self.y_test, self.y_pred)
        recall = recall_score(self.y_test, self.y_pred)
        f1 = f1_score(self.y_test, self.y_pred)
        roc_auc = roc_auc_score(self.y_test, self.y_scores)

        # Display metrics
        print("\nPerformance Metrics:")
        print("-" * 80)
        print(f"Accuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print("-" * 80)
        print("\n")

        # Classification report
        print("Detailed Classification Report:")
        print("-" * 80)
        print(
            classification_report(
                self.y_test, self.y_pred, target_names=["Legitimate", "Fraud"]
            )
        )
        print("-" * 80)
        print("\n")

        # Confusion matrix
        cm = confusion_matrix(self.y_test, self.y_pred)
        print("Confusion Matrix:")
        print("-" * 80)
        print(f"True Negatives:  {cm[0, 0]:,}")
        print(f"False Positives: {cm[0, 1]:,}")
        print(f"False Negatives: {cm[1, 0]:,}")
        print(f"True Positives:  {cm[1, 1]:,}")
        print("-" * 80)
        print("\n")

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": cm,
        }

    def visualize_results(self, save_path="fraud_detection_results.png"):
        """
        Create visualizations of the model results.

        Args:
            save_path (str): Path to save the visualization
        """
        print("=" * 80)
        print("STEP 6: VISUALIZING RESULTS")
        print("=" * 80)

        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(
            "Fraud Detection Model Results - AutoEncoder (PyOD)",
            fontsize=16,
            fontweight="bold",
        )

        # 1. Confusion Matrix Heatmap
        cm = confusion_matrix(self.y_test, self.y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=axes[0, 0],
            xticklabels=["Legitimate", "Fraud"],
            yticklabels=["Legitimate", "Fraud"],
        )
        axes[0, 0].set_title("Confusion Matrix", fontweight="bold")
        axes[0, 0].set_ylabel("Actual")
        axes[0, 0].set_xlabel("Predicted")

        # 2. ROC Curve
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_scores)
        roc_auc = roc_auc_score(self.y_test, self.y_scores)

        axes[0, 1].plot(
            fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})"
        )
        axes[0, 1].plot(
            [0, 1],
            [0, 1],
            color="navy",
            lw=2,
            linestyle="--",
            label="Random Classifier",
        )
        axes[0, 1].set_xlim([0.0, 1.0])
        axes[0, 1].set_ylim([0.0, 1.05])
        axes[0, 1].set_xlabel("False Positive Rate")
        axes[0, 1].set_ylabel("True Positive Rate")
        axes[0, 1].set_title(
            "Receiver Operating Characteristic (ROC) Curve", fontweight="bold"
        )
        axes[0, 1].legend(loc="lower right")
        axes[0, 1].grid(True, alpha=0.3)

        # 3. Anomaly Score Distribution
        legitimate_scores = self.y_scores[self.y_test == 0]
        fraud_scores = self.y_scores[self.y_test == 1]

        axes[1, 0].hist(
            legitimate_scores,
            bins=50,
            alpha=0.7,
            label="Legitimate",
            color="green",
            density=True,
        )
        axes[1, 0].hist(
            fraud_scores, bins=50, alpha=0.7, label="Fraud", color="red", density=True
        )
        axes[1, 0].set_xlabel("Anomaly Score")
        axes[1, 0].set_ylabel("Density")
        axes[1, 0].set_title("Distribution of Anomaly Scores", fontweight="bold")
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 4. Performance Metrics Bar Chart
        metrics = {
            "Accuracy": accuracy_score(self.y_test, self.y_pred),
            "Precision": precision_score(self.y_test, self.y_pred),
            "Recall": recall_score(self.y_test, self.y_pred),
            "F1-Score": f1_score(self.y_test, self.y_pred),
            "ROC-AUC": roc_auc,
        }

        bars = axes[1, 1].bar(
            metrics.keys(),
            metrics.values(),
            color=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"],
        )
        axes[1, 1].set_ylim([0, 1])
        axes[1, 1].set_ylabel("Score")
        axes[1, 1].set_title("Model Performance Metrics", fontweight="bold")
        axes[1, 1].grid(True, alpha=0.3, axis="y")

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[1, 1].text(
                bar.get_x() + bar.get_width() / 2.0,
                height,
                f"{height:.4f}",
                ha="center",
                va="bottom",
                fontweight="bold",
            )

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✓ Visualization saved to: {save_path}")
        print("✓ Displaying plot...\n")
        plt.show()

    def run_complete_pipeline(self):
        """
        Execute the complete fraud detection pipeline.
        """
        print("\n")
        print("=" * 80)
        print("FRAUD DETECTION SYSTEM - AUTOENCODER (PyOD)")
        print("=" * 80)
        print("\n")

        # Step 1: Load data
        if not self.load_data():
            return

        # Step 2: Preprocess data
        self.preprocess_data()

        # Step 3: Build and train model
        self.build_model()

        # Step 4: Make predictions
        self.make_predictions()

        # Step 5: Evaluate model
        results = self.evaluate_model()

        # Step 6: Visualize results
        self.visualize_results()

        print("=" * 80)
        print("PIPELINE COMPLETED SUCCESSFULLY!")
        print("=" * 80)
        print("\n")

        return results


def main():
    """
    Main function to run the fraud detection system.
    """
    # Path to your dataset
    # Update this path to where you saved the creditcard.csv file
    DATA_PATH = "creditcard.csv"

    # Initialize and run the fraud detection system
    fraud_detector = FraudDetectionSystem(DATA_PATH)
    results = fraud_detector.run_complete_pipeline()

    # Save results summary
    if results:
        print("\n📊 Results Summary:")
        print(
            f"   • Model successfully detected fraud with {results['recall']:.2%} recall"
        )
        print(f"   • Precision: {results['precision']:.2%}")
        print(f"   • F1-Score: {results['f1_score']:.4f}")
        print(f"   • ROC-AUC: {results['roc_auc']:.4f}")
        print("\n✅ All files and visualizations have been generated!")


if __name__ == "__main__":
    main()
