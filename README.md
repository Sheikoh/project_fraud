# Project Fraud detection

github link: https://github.com/Sheikoh/project_fraud.git

In this project, the objective is to create two pipelines:
- One training pipeline to train a ML model
- One serving pipeline to use it live

## Training pipeline 
The training pipeline is very basic:
It trains a fraud assessment model in order to assess the legitimacy of a given paiement.
The baseline version uses a simple Linear regression, since performances are not the main focus in this study.

## Fraud detection pipeline 

Using Airflow, a DAG was created to serve the model and result in a prediction. It consists in three steps:
- Retrieve the payment data from the online API
- Using thos data, the next step fetches the model from the mlflow server where it was logged and infer the fraud using the data collected.
- Finally, the data and the prediction are logged in an OLTP database (e.g. NeonDB).

Additional steps could be added, such as plotting the results in a Dashboard, or sending a warning email in case of fraud.
