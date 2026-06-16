# Customer Churn Azure ML Lab

This lab trains, evaluates, registers, and deploys a customer churn model using Azure Machine Learning and Azure DevOps.

## Folder structure

```text
customer_churn_azureml_lab/
├── azure-pipelines.yml
├── data/customer_churn.csv
├── ml/compute.yml
├── ml/job.yml
├── ml/endpoint.yml
├── ml/deployment.yml
├── src/train.py
├── src/score.py
├── src/conda.yaml
└── test/sample-request.json
```

## Target column

`churn`

Values:

- `Yes` = customer is likely to leave
- `No` = customer is likely to stay

## Local test

```bash
cd customer_churn_azureml_lab
python -m pip install pandas scikit-learn joblib
python src/train.py --data data/customer_churn.csv --model_dir model
```

## Azure DevOps variables to change

Open `azure-pipelines.yml` and update:

```yaml
azureServiceConnection: 'YOUR-AZURE-SERVICE-CONNECTION'
resourceGroup: 'YOUR-RG-NAME'
workspaceName: 'YOUR-AZUREML-WORKSPACE-NAME'
location: 'eastus'
```

## Azure ML output

The pipeline will:

1. Create or reuse `cpu-cluster`
2. Run a training job
3. Register model as `customer-churn-model`
4. Create managed online endpoint `customer-churn-endpoint`
5. Deploy `blue` deployment
6. Invoke the endpoint using `test/sample-request.json`
