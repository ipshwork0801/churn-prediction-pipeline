# Customer Churn Prediction Pipeline

A data engineering and ML pipeline that predicts customer churn risk using health scoring and machine learning.

## Business Context
In enterprise SaaS, identifying churn risk early is the difference between saving an account and losing it. This pipeline replicates the health scoring model I built at IBM/StreamSets that caught at-risk accounts 60 days earlier than traditional methods — recovering $1.2M in at-risk ARR.

## Pipeline Architecture
Raw Customer Data → Health Scoring (Python) → ML Prediction (scikit-learn) → Risk Segmentation → Visual Reports

## Health Scoring Model
- Feature Adoption: 25 pts
- Engagement: 25 pts
- Support Health: 25 pts
- NPS Score: 15 pts
- Payment Health: 10 pts

## Results on Sample Dataset
- 20 enterprise customers analysed
- 45% churn rate in dataset
- $678,000 ARR identified at high risk
- Top predictors: health score, engagement, support tickets

## Setup & Run
pip3 install -r requirements.txt
python3 python/ingest.py
python3 python/predict.py

## Tech Stack
Python, pandas, scikit-learn, matplotlib, SQL
