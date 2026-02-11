# Lab 08 Instructor Guide: Production ML Pipeline with Airflow + MLflow

**Duration:** 60 minutes  
**Format:** Hands-on Lab

---

## Lab Overview

This lab has students build a complete ML pipeline that:
1. Processes **real sales data** (not simulated)
2. Trains a classification model
3. Tracks experiments in MLflow
4. Registers models in MLflow Model Registry
5. Implements production patterns (retries, alerts, configuration)

This is a capstone-style lab connecting orchestration with ML experiment tracking.

---

## Pre-Lab Checklist

### Environment Requirements

- [ ] Python 3.8-3.11
- [ ] Airflow 2.7+ (from Lesson 7)
- [ ] MLflow 2.8+
- [ ] scikit-learn 1.3+
- [ ] pandas 2.0+
- [ ] Sufficient RAM (4GB+)
- [ ] Ports 8080 (Airflow) and 5000 (MLflow) available

### Data Requirements

- [ ] `sales_transactions.csv` available (from week-03 datasets)
- [ ] Students have file path to dataset

### Quick Environment Test

```bash
python -c "import mlflow; print(f'MLflow: {mlflow.__version__}')"
python -c "import sklearn; print(f'sklearn: {sklearn.__version__}')"
```

---

## Time Allocation

| Part | Duration | Focus |
|------|----------|-------|
| Part 0: Setup | 10 min | Airflow + MLflow environment |
| Part 1: Basic DAG | 15 min | Extract, feature engineering |
| Part 2: MLflow Integration | 15 min | Training with tracking |
| Part 3: Run and Observe | 10 min | Execute and view UI |
| Part 4: Failure Testing | 5 min | Threshold failure |
| Part 5: Experiment | 5 min | Hyperparameter comparison |

---

## Part-by-Part Guidance

### Part 0: Environment Setup (10 min)

**Key Points:**
- Students need **two terminals**: one for MLflow server, one for Airflow
- MLflow server must be running before DAG executes
- Airflow Variables must be configured correctly

**Common Issues:**

| Issue | Solution |
|-------|----------|
| MLflow server won't start | Check if port 5000 is in use (`lsof -i :5000`) |
| DAG can't connect to MLflow | Verify `mlflow_tracking_uri` Variable is set |
| Can't find dataset | Help students set correct `data_path` Variable |
| Import errors | Ensure all packages installed in same environment |

**Fallback:** If MLflow setup fails, students can:
1. Skip the server and use local file tracking (`mlflow.set_tracking_uri("./mlruns")`)
2. Pair with a classmate who has it working

---

### Part 1: Basic ML Pipeline DAG (15 min)

**Key Points:**
- DAG uses **real data** from `sales_transactions.csv`
- TaskFlow API (`@dag`, `@task`) is the modern pattern
- Configuration comes from Airflow Variables

**Teaching Moment:**
When students reach the `engineer_features` task:
> "Notice we're creating a binary classification target: 'is this a high-value transaction?' This is a common pattern — turning business questions into ML problems."

**Common Mistakes:**
- Forgetting to convert lists back to numpy arrays
- Wrong file path in `extract_data`
- Missing Variable configuration

---

### Part 2: MLflow Integration (15 min)

**Key Points:**
- `mlflow.start_run()` creates a new experiment run
- Parameters, metrics, and artifacts are logged separately
- `mlflow.sklearn.log_model()` serializes the model

**Teaching Moment:**
When showing the training task:
> "Every hyperparameter is logged. Three months from now, you can answer: 'What settings produced our best model?' This is what the Etsy case study was missing."

**Discussion Prompt:**
> "What happens if we forget to log a parameter? What's the impact?"

*Answer: That experiment can't be reproduced exactly.*

---

### Part 3: Run and Observe (10 min)

**Key Points:**
- Show both UIs side-by-side if possible
- Walk through MLflow experiment comparison
- Point out the Model Registry

**MLflow UI Walkthrough:**
1. Experiments → Click run → Parameters tab
2. Same run → Metrics tab
3. Same run → Artifacts tab → model folder
4. Models → high_value_classifier → Version history

**Discussion Prompt:**
> "If production accuracy drops tomorrow, how would you use MLflow to debug it?"

*Answer: Compare recent runs, check parameter changes, look at training data dates.*

---

### Part 4: Failure Testing (5 min)

**Key Points:**
- Changing `accuracy_threshold` to 0.99 forces failure
- The alert callback fires (printed to logs)
- Model is NOT registered when threshold fails

**Teaching Moment:**
> "This is the quality gate. In production, you'd never auto-deploy a model that doesn't meet your bar. The Etsy disaster happened because they had no gate."

---

### Part 5: Experiment Comparison (5 min)

**Key Points:**
- Show how to compare runs in MLflow
- Different hyperparameters → different results
- All runs are preserved (can always go back)

**If Time Permits:**
Have students try:
- `n_estimators=50` (faster but possibly worse)
- `max_depth=3` (simpler model)

Then compare all three runs.

---

## Common Student Questions

### Q: Why do we need both Airflow and MLflow?
**A:** Different purposes:
- Airflow: *When* does training run? Did it succeed? How long did it take?
- MLflow: *What* was trained? What hyperparameters? What accuracy?

### Q: Can MLflow work without Airflow?
**A:** Yes! MLflow can be used from notebooks, scripts, anywhere. Airflow just automates the scheduling.

### Q: Where are the MLflow artifacts actually stored?
**A:** In the `mlruns/` directory (local setup) or S3/GCS (production setup).

### Q: How do I promote a model to Production?
**A:** Use the MLflow UI or API to transition the model version stage from "Staging" to "Production". Covered in Stretch Goal 1.

### Q: What if my model never meets the threshold?
**A:** That's the point! You need to improve features, get more data, or tune hyperparameters. The pipeline prevents bad models from deploying.

---

## Assessment Criteria

| Criterion | Points | Description |
|-----------|--------|-------------|
| Environment Setup | 15 | Both Airflow and MLflow running |
| DAG Executes | 20 | All tasks complete successfully |
| MLflow Tracking | 25 | Params, metrics, artifacts logged |
| Model Registry | 20 | Model registered when threshold met |
| Failure Testing | 10 | Observed threshold failure behavior |
| Experiment Comparison | 10 | Compared multiple runs in MLflow |

**Total: 100 points**

---

## Wrap-Up Discussion (5 minutes)

After the lab, discuss:

1. **What would you add for production?**
   - Expected: More metrics, data validation, Slack alerts, staging environment

2. **How does this connect to the Etsy case study?**
   - Expected: We now have versioning, can compare runs, can rollback

3. **When would you NOT use MLflow?**
   - Expected: Simple pipelines with no ML, one-off analysis, infrequent retraining

---

## Post-Lab Notes

- Students who finish early should attempt stretch goals
- Note any common environment issues for future improvements
- Collect feedback on MLflow setup complexity

---

## Resources for Instructors

- [MLflow Quickstart](https://mlflow.org/docs/latest/quickstart.html)
- [MLflow + Airflow Integration](https://www.astronomer.io/guides/airflow-mlflow/)
- [Model Registry Guide](https://mlflow.org/docs/latest/model-registry.html)
