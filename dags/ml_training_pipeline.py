"""
Lab 08: Production ML Pipeline with Airflow + MLflow (SOLUTION)

This DAG demonstrates:
- Real data processing (sales_transactions.csv)
- MLflow experiment tracking (params, metrics, artifacts)
- Production patterns (retries, alerts, configuration)
- Model registration in MLflow Model Registry

Pipeline structure:
extract_data >> engineer_features >> train_model >> evaluate_and_register
"""

import mlflow
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from airflow.decorators import dag, task
from airflow.models import Variable

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


# =============================================================================
# CONFIGURATION (from Airflow Variables)
# =============================================================================

ENVIRONMENT = Variable.get("environment", default_var="dev")
ACCURACY_THRESHOLD = float(Variable.get("accuracy_threshold", default_var="0.75"))
MLFLOW_TRACKING_URI = Variable.get("mlflow_tracking_uri", default_var="http://localhost:5000")
DATA_PATH = Variable.get("data_path", default_var="../datasets")

# Environment-specific settings
if ENVIRONMENT == "prod":
    SCHEDULE = "0 2 * * *"  # Daily at 2 AM
    RETRIES = 3
else:
    SCHEDULE = None  # Manual only in dev
    RETRIES = 1

# Set MLflow tracking URI
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# =============================================================================
# ALERT CALLBACK
# =============================================================================

def alert_on_failure(context):
    """Send alert when task fails after all retries."""
    task_instance = context['task_instance']
    
    print("=" * 60)
    print("TASK FAILURE ALERT")
    print("=" * 60)
    print(f"DAG: {context['dag'].dag_id}")
    print(f"Task: {task_instance.task_id}")
    print(f"Execution Date: {context['logical_date']}")
    print(f"Try Number: {task_instance.try_number}")
    print(f"Log URL: {task_instance.log_url}")
    print("=" * 60)


# =============================================================================
# DAG DEFINITION
# =============================================================================

@dag(
    dag_id="ml_training_pipeline",
    schedule=SCHEDULE,
    start_date=datetime(2025, 1, 1),
    catchup=False,
    default_args={
        "owner": "ml_team",
        "retries": RETRIES,
        "retry_delay": timedelta(minutes=2),
        "on_failure_callback": alert_on_failure,
    },
    tags=["ml", "training", ENVIRONMENT],
)
def ml_training_pipeline():
    
    @task
    def extract_data():
        """Load sales transaction data."""
        file_path = f"{DATA_PATH}/sales_transactions.csv"
        print(f"Loading data from {file_path}")
        
        df = pd.read_csv(file_path)
        print(f"Loaded {len(df)} records")
        
        # Validation
        required_columns = ['quantity', 'unit_price', 'total_amount', 'category', 'region']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        return df.to_dict('records')
    
    
    @task
    def engineer_features(raw_data: list):
        """Create features for classification model."""
        df = pd.DataFrame(raw_data)
        print(f"Engineering features for {len(df)} records")
        
        # Encode categorical variables
        le_category = LabelEncoder()
        le_region = LabelEncoder()
        
        df['category_encoded'] = le_category.fit_transform(df['category'])
        df['region_encoded'] = le_region.fit_transform(df['region'])
        
        # Create features
        feature_columns = ['quantity', 'unit_price', 'category_encoded', 'region_encoded']
        X = df[feature_columns].values
        
        # Target: high-value transaction (total_amount > 100)
        y = (df['total_amount'] > 100).astype(int).values
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Training set: {len(X_train)} samples")
        print(f"Test set: {len(X_test)} samples")
        print(f"Positive class ratio: {y.mean():.2%}")
        
        return {
            "X_train": X_train.tolist(),
            "X_test": X_test.tolist(),
            "y_train": y_train.tolist(),
            "y_test": y_test.tolist(),
            "feature_names": feature_columns,
            "n_samples": len(df),
            "positive_ratio": float(y.mean()),
        }
    
    
    @task
    def train_model(features: dict):
        """Train model with MLflow experiment tracking."""
        X_train = np.array(features["X_train"])
        X_test = np.array(features["X_test"])
        y_train = np.array(features["y_train"])
        y_test = np.array(features["y_test"])
        
        # Hyperparameters
        n_estimators = 100
        max_depth = 10
        min_samples_split = 5
        
        # Set experiment
        mlflow.set_experiment("high_value_transaction_classifier")
        
        run_name = f"training_{ENVIRONMENT}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        with mlflow.start_run(run_name=run_name):
            
            # Log parameters
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_param("min_samples_split", min_samples_split)
            mlflow.log_param("environment", ENVIRONMENT)
            mlflow.log_param("training_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("feature_names", str(features["feature_names"]))
            
            print(f"Training RandomForestClassifier...")
            print(f"  n_estimators: {n_estimators}")
            print(f"  max_depth: {max_depth}")
            
            # Train
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            
            # Evaluate
            y_pred = model.predict(X_test)
            
            accuracy = accuracy_score(y_test, y_pred)
            precision = precision_score(y_test, y_pred)
            recall = recall_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred)
            
            # Log metrics
            mlflow.log_metric("accuracy", accuracy)
            mlflow.log_metric("precision", precision)
            mlflow.log_metric("recall", recall)
            mlflow.log_metric("f1_score", f1)
            
            print(f"\nModel Performance:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1 Score:  {f1:.4f}")
            
            # Log model
            mlflow.sklearn.log_model(model, "model")
            
            run_id = mlflow.active_run().info.run_id
            
            return {
                "run_id": run_id,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
    
    
    @task
    def evaluate_and_register(train_result: dict):
        """Register model if accuracy exceeds threshold."""
        accuracy = train_result["accuracy"]
        run_id = train_result["run_id"]
        
        print(f"\nEvaluating model against threshold...")
        print(f"  Model accuracy: {accuracy:.4f}")
        print(f"  Threshold: {ACCURACY_THRESHOLD}")
        
        if accuracy >= ACCURACY_THRESHOLD:
            print(f"\nModel PASSED threshold!")
            print(f"Registering model in MLflow Model Registry...")
            
            model_uri = f"runs:/{run_id}/model"
            model_version = mlflow.register_model(
                model_uri=model_uri,
                name="high_value_classifier"
            )
            
            print(f"Model registered as version {model_version.version}")
            
            return {
                "registered": True,
                "version": model_version.version,
                "accuracy": accuracy,
            }
        else:
            raise ValueError(
                f"Model accuracy {accuracy:.4f} is below threshold {ACCURACY_THRESHOLD}. "
                f"Model NOT registered."
            )
    
    
    # Task dependencies
    raw_data = extract_data()
    features = engineer_features(raw_data)
    train_result = train_model(features)
    evaluate_and_register(train_result)


# Instantiate the DAG
ml_pipeline = ml_training_pipeline()
