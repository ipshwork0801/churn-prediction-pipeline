"""
Customer Churn Prediction Pipeline
Step 2: Machine Learning Churn Prediction
Author: Ipshita Mukherjee
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import os

df = pd.read_csv('outputs/scored_customers.csv')
print(f"Loaded {len(df)} customers")

features = [
    'health_score','adoption_score','engagement_score',
    'support_score','nps_health_score','payment_score',
    'contract_value','last_login_days_ago',
    'support_tickets_last_90d','features_used',
    'nps_score','payment_delays'
]

X = df[features]
y = df['churned']

print(f"Churn rate: {y.mean()*100:.1f}%")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
print("\nModel Evaluation:")
print(classification_report(y_test, y_pred))

importance_df = pd.DataFrame({
    'feature': features,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop Churn Predictors:")
print(importance_df.head(5))

df['churn_probability'] = model.predict_proba(scaler.transform(X))[:, 1]
df['churn_risk'] = pd.cut(df['churn_probability'], bins=[0, 0.3, 0.6, 1.0], labels=['LOW', 'MEDIUM', 'HIGH'])

output_cols = ['customer_id','company_name','industry','contract_value','health_score','health_band','churn_probability','churn_risk','churned']
df[output_cols].to_csv('outputs/churn_predictions.csv', index=False)
print("Predictions saved to outputs/churn_predictions.csv")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Churn Prediction Results', fontsize=16, fontweight='bold')

colors_imp = ['#1D9E75' if i < 3 else '#94A3B8' for i in range(len(importance_df))]
axes[0].barh(importance_df['feature'], importance_df['importance'], color=colors_imp)
axes[0].set_title('Feature Importance')
axes[0].set_xlabel('Importance Score')

risk_colors = {'LOW': '#1D9E75', 'MEDIUM': '#EF9F27', 'HIGH': '#E24B4A'}
risk_counts = df['churn_risk'].value_counts()
axes[1].bar(risk_counts.index, risk_counts.values, color=[risk_colors[r] for r in risk_counts.index])
axes[1].set_title('Churn Risk Distribution')
axes[1].set_xlabel('Risk Level')
axes[1].set_ylabel('Number of Customers')

axes[2].hist(df['churn_probability'], bins=10, color='#4338CA', edgecolor='white')
axes[2].set_title('Churn Probability Distribution')
axes[2].set_xlabel('Churn Probability')
axes[2].set_ylabel('Number of Customers')

plt.tight_layout()
plt.savefig('outputs/reports/churn_predictions.png', dpi=150, bbox_inches='tight')
print("Charts saved!")

print("\nChurn Prediction Complete!")
print(f"High risk accounts: {len(df[df['churn_risk']=='HIGH'])}")
print(f"Medium risk accounts: {len(df[df['churn_risk']=='MEDIUM'])}")
print(f"Low risk accounts: {len(df[df['churn_risk']=='LOW'])}")
high_risk_arr = df[df['churn_risk']=='HIGH']['contract_value'].sum()
print(f"ARR at high risk: ${high_risk_arr:,.0f}")
