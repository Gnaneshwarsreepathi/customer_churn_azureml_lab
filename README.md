# Customer Churn Prediction – Azure MLOps Project

## Project Overview

This project demonstrates an end-to-end MLOps workflow using Azure Machine Learning and Azure DevOps.

The objective is to predict whether a telecom customer is likely to leave the company (Customer Churn) based on customer demographics, subscription details, service usage, and billing information.

The project covers the complete machine learning lifecycle:

* Data preparation
* Model training
* Model evaluation
* Model registration
* Environment creation
* Real-time endpoint deployment
* Online inference
* CI/CD automation using Azure DevOps

---

## Business Problem

Customer churn is a major challenge for subscription-based businesses.

Retaining existing customers is often more cost-effective than acquiring new ones.

Using machine learning, organizations can identify customers who are at risk of leaving and proactively take retention actions.

---

## Solution Architecture

1. Customer churn dataset stored in Azure Machine Learning workspace.
2. Training script builds a machine learning model using Scikit-Learn.
3. Model performance is evaluated using classification metrics.
4. Trained model is registered in Azure Machine Learning Model Registry.
5. A custom inference environment is created.
6. Managed Online Endpoint is provisioned.
7. Model is deployed as a real-time REST API.
8. Test requests are sent to the endpoint for predictions.
9. Azure DevOps pipeline automates the workflow.

---

## Technologies Used

* Azure Machine Learning
* Azure ML Managed Online Endpoints
* Azure DevOps
* Python
* Scikit-Learn
* Pandas
* Joblib
* YAML
* GitHub

---

## Project Structure

customer_churn_azureml_lab/

├── data/

│   └── customer_churn.csv

├── ml/

│   ├── compute.yml

│   ├── job.yml

│   ├── endpoint.yml

│   ├── deployment.yml

│   └── environment.yml

├── src/

│   ├── train.py

│   ├── score.py

│   └── conda.yaml

├── test/

│   └── sample-request.json

├── azure-pipelines.yml

└── README.md

---

## Model Training

The model is trained using customer features such as:

* Gender
* Senior Citizen
* Partner
* Dependents
* Tenure Months
* Phone Service
* Internet Service
* Contract Type
* Paperless Billing
* Payment Method
* Monthly Charges
* Total Charges
* Support Tickets
* Usage (GB)

Target Variable:

* Yes → Customer likely to churn
* No → Customer likely to stay

---

## Model Evaluation Results

Training completed successfully with the following metrics:

* Accuracy: 76%
* Precision: 72%
* Recall: 63%
* F1 Score: 67%
* ROC AUC: 79%

These metrics indicate that the model can reasonably identify customers who are likely to leave.

---

## Azure ML Deployment Workflow

### Step 1 – Train Model

Azure ML Job executes:

train.py

### Step 2 – Register Model

Registered Model:

customer-churn-model

### Step 3 – Create Environment

Custom Environment:

churn-inference-env

Includes:

* pandas
* scikit-learn
* joblib
* azureml-inference-server-http

### Step 4 – Create Endpoint

Managed Online Endpoint:

customer-churn-endpoint-gnanesh

### Step 5 – Deploy Model

Deployment Name:

blue

### Step 6 – Real-Time Inference

The endpoint exposes a REST API that accepts customer data and returns:

* Churn Prediction
* Churn Probability

Example Response:

{
"churn_prediction": "Yes",
"churn_probability": 0.6876
}

Interpretation:

* Customer likely to churn
* Probability = 68.76%

---

## CI/CD Pipeline

Azure DevOps Pipeline automates:

* Azure ML Job Submission
* Model Registration
* Endpoint Deployment
* Inference Testing

Pipeline Configuration:

azure-pipelines.yml

---

## Key Learning Outcomes

Through this project I gained hands-on experience with:

* Azure Machine Learning
* Managed Online Endpoints
* Model Deployment
* Environment Management
* Model Registry
* Real-Time Inference APIs
* Azure DevOps CI/CD
* MLOps Best Practices

---

## Future Enhancements

* Model Monitoring
* Data Drift Detection
* Automated Retraining
* A/B Deployment Strategies
* Model Versioning Automation

---

## Author

Gnaneshwar Sreepathi

Azure MLOps | Data Engineering | Machine Learning
