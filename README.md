# Lab 08: Production ML Pipeline with Airflow + MLflow

**Duration:** 60 minutes  
**Format:** Hands-on Lab  
**Tools:** Apache Airflow, MLflow, scikit-learn

---

## Overview

In this lab, you will build a production-grade ML pipeline that:
1. Processes **real sales data** from the course datasets
2. Trains a classification model with **MLflow experiment tracking**
3. Implements **production patterns** (retries, alerts, configuration)
4. Registers models in the **MLflow Model Registry**

This lab bridges orchestration (Airflow) with experiment tracking (MLflow) — the foundation of production ML systems.

---

## Learning Objectives

By the end of this lab, you will be able to:

1. Set up a local MLflow tracking server
2. Build an Airflow DAG that trains ML models with real data
3. Log parameters, metrics, and artifacts to MLflow
4. Configure production patterns (retries, failure callbacks)
5. Use Airflow Variables for environment configuration
6. Register and version models in MLflow Model Registry
7. View experiment results in the MLflow UI

---

## Scenario

You are an ML engineer at **RetailPulse**. Your task is to build an automated pipeline that:

1. **Extracts** sales transaction data daily
2. **Engineers features** for a classification model
3. **Trains** a model to predict high-value transactions (total_amount > $100)
4. **Tracks** all experiments in MLflow
5. **Registers** models that meet the accuracy threshold

The pipeline must be:
- **Observable** — All experiments tracked in MLflow
- **Reproducible** — Any model can be retrained with logged parameters
- **Robust** — Handles failures with appropriate retries
- **Configurable** — Works in dev and prod with different settings

---

## Part 0: Environment Setup (10 minutes)

### Step 1: Create Project Directory

```bash
mkdir -p ~/airflow-mlflow-lab/dags
cd ~/airflow-mlflow-lab
```

### Step 2: Install Dependencies

```bash
# Set Airflow home
export AIRFLOW_HOME=~/airflow-mlflow-lab

# Install packages
pip install "apache-airflow==2.7.3" \
    mlflow>=2.8.0 \
    scikit-learn>=1.3.0 \
    pandas>=2.0.0
```

### Step 3: Initialize Airflow

```bash
airflow db init

airflow users create \
    --username admin \
    --firstname Admin \
    --lastname User \
    --role Admin \
    --email admin@example.com \
    --password admin
```

### Step 4: Start MLflow Tracking Server

Open a **new terminal** and run:

```bash
cd ~/airflow-mlflow-lab

# Start MLflow server
mlflow server \
    --backend-store-uri sqlite:///mlflow.db \
    --default-artifact-root ./mlruns \
    --host 0.0.0.0 \
    --port 5000
```

Keep this terminal open. MLflow UI will be at: **http://localhost:5000**

### Step 5: Start Airflow

In another terminal:

```bash
export AIRFLOW_HOME=~/airflow-mlflow-lab
airflow standalone
```

Airflow UI will be at: **http://localhost:8080**

### Step 6: Copy Dataset

Copy the sales transactions data to your lab directory:

```bash
cp /path/to/course/datasets/sales_transactions.csv ~/airflow-mlflow-lab/data/
# Or create a data directory and copy the file manually
mkdir -p ~/airflow-mlflow-lab/data
```

### Step 7: Configure Airflow Variables

In the Airflow UI (http://localhost:8080):
1. Go to **Admin → Variables**
2. Add the following variables:

| Key | Value |
|-----|-------|
| `environment` | `dev` |
| `accuracy_threshold` | `0.75` |
| `mlflow_tracking_uri` | `http://localhost:5000` |
| `data_path` | `/home/<user>/airflow-mlflow-lab/data` |

---

## Part 1: Basic ML Pipeline DAG (15 minutes)

### Task 1.1: Create the DAG File

Create `~/airflow-mlflow-lab/dags/ml_training_pipeline.py`:

```python
"""
Lab 08: Production ML Pipeline with Airflow + MLflow

This DAG demonstrates:
- Real data processing
- MLflow experiment tracking
- Production patterns (retries, alerts, configuration)
- Model registration
"""

import os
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
# CONFIGURATION
# =============================================================================

ENVIRONMENT = Variable.get("environment", default_var="dev")
ACCURACY_THRESHOLD = float(Variable.get("accuracy_threshold", default_var="0.75"))
MLFLOW_TRACKING_URI = Variable.get("mlflow_tracking_uri", default_var="http://localhost:5000")
DATA_PATH = Variable.get("data_path", default_var="./data")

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
    print("🚨 TASK FAILURE ALERT")
    print("=" * 60)
    print(f"DAG: {context['dag'].dag_id}")
    print(f"Task: {task_instance.task_id}")
    print(f"Execution Date: {context['logical_date']}")
    print(f"Try Number: {task_instance.try_number}")
    print(f"Log URL: {task_instance.log_url}")
    print("=" * 60)
    
    # In production: send to Slack, PagerDuty, email, etc.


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
    doc_md="""
    ## ML Training Pipeline
    
    Trains a classifier to predict high-value transactions.
    
    ### Data
    Uses sales_transactions.csv from the RetailPulse dataset.
    
    ### Model
    RandomForestClassifier predicting if total_amount > $100
    
    ### Tracking
    All experiments logged to MLflow.
    """,
)
def ml_training_pipeline():
    
    # TODO: Implement tasks in the following sections
    pass

# Instantiate the DAG
ml_pipeline = ml_training_pipeline()
```

### Task 1.2: Implement the Extract Task

Add this task inside the DAG function:

```python
    @task
    def extract_data():
        """
        Load sales transaction data.
        
        Returns dictionary with train/test split.
        """
        print(f"Loading data from {DATA_PATH}/sales_transactions.csv")
        
        # Load the real dataset
        df = pd.read_csv(f"{DATA_PATH}/sales_transactions.csv")
        print(f"Loaded {len(df)} records")
        
        # Quick data validation
        required_columns = ['quantity', 'unit_price', 'total_amount', 'category', 'region']
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        return df.to_dict('records')
```

### Task 1.3: Implement the Feature Engineering Task

```python
    @task
    def engineer_features(raw_data: list):
        """
        Create features for the classification model.
        
        Target: Predict if total_amount > 100 (high-value transaction)
        """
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
        
        # Create target: high-value transaction (total_amount > 100)
        y = (df['total_amount'] > 100).astype(int).values
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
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
        }
```

---

## Part 2: MLflow Integration (15 minutes)

### Task 2.1: Implement the Training Task with MLflow

```python
    @task
    def train_model(features: dict):
        """
        Train model with MLflow experiment tracking.
        
        Logs:
        - Parameters: hyperparameters, data info
        - Metrics: accuracy, precision, recall, f1
        - Artifacts: trained model
        """
        # Convert back to numpy arrays
        X_train = np.array(features["X_train"])
        X_test = np.array(features["X_test"])
        y_train = np.array(features["y_train"])
        y_test = np.array(features["y_test"])
        
        # Hyperparameters
        n_estimators = 100
        max_depth = 10
        min_samples_split = 5
        
        # Set experiment name
        mlflow.set_experiment("high_value_transaction_classifier")
        
        # Start MLflow run
        with mlflow.start_run(run_name=f"training_{ENVIRONMENT}_{datetime.now().strftime('%Y%m%d_%H%M')}"):
            
            # Log parameters
            mlflow.log_param("n_estimators", n_estimators)
            mlflow.log_param("max_depth", max_depth)
            mlflow.log_param("min_samples_split", min_samples_split)
            mlflow.log_param("environment", ENVIRONMENT)
            mlflow.log_param("training_samples", len(X_train))
            mlflow.log_param("test_samples", len(X_test))
            mlflow.log_param("feature_names", features["feature_names"])
            
            print(f"Training RandomForestClassifier...")
            print(f"  n_estimators: {n_estimators}")
            print(f"  max_depth: {max_depth}")
            print(f"  min_samples_split: {min_samples_split}")
            
            # Train model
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
            
            # Log model artifact
            mlflow.sklearn.log_model(
                model, 
                "model",
                registered_model_name=None  # We'll register in next task if threshold met
            )
            
            # Get run ID for downstream tasks
            run_id = mlflow.active_run().info.run_id
            
            return {
                "run_id": run_id,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
            }
```

### Task 2.2: Implement the Evaluate and Register Task

```python
    @task
    def evaluate_and_register(train_result: dict):
        """
        Evaluate model against threshold and register if passing.
        
        Only registers model in MLflow Model Registry if accuracy
        exceeds the configured threshold.
        """
        accuracy = train_result["accuracy"]
        run_id = train_result["run_id"]
        
        print(f"\nEvaluating model against threshold...")
        print(f"  Model accuracy: {accuracy:.4f}")
        print(f"  Threshold: {ACCURACY_THRESHOLD}")
        
        if accuracy >= ACCURACY_THRESHOLD:
            print(f"\n✅ Model PASSED threshold!")
            print(f"Registering model in MLflow Model Registry...")
            
            # Register the model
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
            # Fail the task if model doesn't meet threshold
            raise ValueError(
                f"Model accuracy {accuracy:.4f} is below threshold {ACCURACY_THRESHOLD}. "
                f"Model NOT registered."
            )
```

### Task 2.3: Define Task Dependencies

At the end of the DAG function, add:

```python
    # Task dependencies
    raw_data = extract_data()
    features = engineer_features(raw_data)
    train_result = train_model(features)
    evaluate_and_register(train_result)
```

---

## Part 3: Run and Observe (10 minutes)

### Task 3.1: Verify DAG Appears in Airflow

1. Refresh Airflow UI (http://localhost:8080)
2. Look for `ml_training_pipeline` in the DAG list
3. Click on the DAG to view its structure

### Task 3.2: Trigger the Pipeline

1. Toggle the DAG to "On"
2. Click "Trigger DAG"
3. Watch the tasks execute in Graph view

### Task 3.3: View MLflow Experiments

1. Open MLflow UI (http://localhost:5000)
2. Click on "high_value_transaction_classifier" experiment
3. Explore the logged run:
   - Check **Parameters** tab
   - Check **Metrics** tab
   - Check **Artifacts** tab (see the logged model)

### Task 3.4: View Model Registry

1. In MLflow UI, click "Models" in the top nav
2. Find "high_value_classifier"
3. See the registered model version

---

## Part 4: Test Failure Handling (5 minutes)

### Task 4.1: Lower the Threshold to Cause Failure

In Airflow UI → Admin → Variables:
- Change `accuracy_threshold` to `0.99`

### Task 4.2: Trigger Another Run

1. Trigger the DAG again
2. Watch the `evaluate_and_register` task fail
3. Check the task logs to see the failure message
4. Notice the alert printed in logs

### Task 4.3: Restore Threshold

Change `accuracy_threshold` back to `0.75`.

---

## Part 5: Experiment with Hyperparameters (5 minutes)

### Task 5.1: Create a New Training Run

Modify the hyperparameters in the `train_model` task:

```python
# Try different hyperparameters
n_estimators = 200  # was 100
max_depth = 15      # was 10
```

### Task 5.2: Trigger and Compare

1. Trigger the DAG
2. In MLflow UI, compare the two runs:
   - Click both run checkboxes
   - Click "Compare"
   - See the parameter and metric differences

---

## Stretch Goals (Optional)

### Stretch 1: Add Model Promotion Task

Add a task that promotes the model to "Staging":

```python
@task
def promote_to_staging(register_result: dict):
    """Promote model to Staging stage."""
    if register_result["registered"]:
        client = mlflow.tracking.MlflowClient()
        client.transition_model_version_stage(
            name="high_value_classifier",
            version=register_result["version"],
            stage="Staging"
        )
        print(f"Model v{register_result['version']} promoted to Staging")
```

### Stretch 2: Add Data Validation Task

Add a task that validates data quality before training:

```python
@task
def validate_data(raw_data: list):
    """Validate data quality."""
    df = pd.DataFrame(raw_data)
    
    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.any():
        raise ValueError(f"Found null values: {null_counts[null_counts > 0].to_dict()}")
    
    # Check minimum record count
    if len(df) < 1000:
        raise ValueError(f"Insufficient data: {len(df)} records (need 1000+)")
    
    return raw_data
```

### Stretch 3: Add Feature Importance Logging

Log feature importance as an artifact:

```python
# After training, add:
import json

importance = dict(zip(
    features["feature_names"], 
    model.feature_importances_.tolist()
))
mlflow.log_dict(importance, "feature_importance.json")
```

---

## Submission Checklist

Before completing the lab, verify:

- [ ] Airflow and MLflow servers running
- [ ] DAG appears in Airflow UI
- [ ] Pipeline executes successfully
- [ ] MLflow shows logged experiment with params/metrics
- [ ] Model appears in MLflow Model Registry
- [ ] Observed failure behavior with high threshold
- [ ] Compared multiple experiment runs in MLflow

---

## Key Concepts Applied

| Concept | Where Applied |
|---------|---------------|
| Real data processing | `extract_data` loads sales_transactions.csv |
| MLflow experiment tracking | `train_model` logs params, metrics, artifacts |
| Model registry | `evaluate_and_register` registers passing models |
| Failure callbacks | `alert_on_failure` function |
| Airflow Variables | Environment, threshold, paths |
| Retry configuration | `default_args` with retries |
| TaskFlow API | `@dag` and `@task` decorators |

---

## Cleanup

```bash
# Stop Airflow (Ctrl+C in terminal)
# Stop MLflow server (Ctrl+C in terminal)

# Optional: Remove lab directory
rm -rf ~/airflow-mlflow-lab
```
