"""
Customer Churn Prediction Pipeline
Step 1: Data Ingestion and Health Scoring
Author: Ipshita Mukherjee
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ─── LOAD DATA ───
print("Loading customer data...")
df = pd.read_csv('data/raw/customers.csv')
print(f"Loaded {len(df)} customers")
print(df.head())

# ─── HEALTH SCORING ───
print("\nCalculating health scores...")

def calculate_health_score(row):
    # Feature adoption (0-25)
    adoption = round((row['features_used'] / row['total_features']) * 25, 2)
    
    # Engagement (0-25)
    if row['last_login_days_ago'] <= 7:
        engagement = 25
    elif row['last_login_days_ago'] <= 14:
        engagement = 20
    elif row['last_login_days_ago'] <= 30:
        engagement = 15
    elif row['last_login_days_ago'] <= 60:
        engagement = 5
    else:
        engagement = 0
    
    # Support health (0-25)
    if row['support_tickets_last_90d'] == 0:
        support = 25
    elif row['support_tickets_last_90d'] <= 2:
        support = 20
    elif row['support_tickets_last_90d'] <= 5:
        support = 10
    elif row['support_tickets_last_90d'] <= 10:
        support = 5
    else:
        support = 0
    
    # NPS (0-15)
    if row['nps_score'] >= 8:
        nps = 15
    elif row['nps_score'] >= 6:
        nps = 10
    elif row['nps_score'] >= 4:
        nps = 5
    else:
        nps = 0
    
    # Payment (0-10)
    if row['payment_delays'] == 0:
        payment = 10
    elif row['payment_delays'] == 1:
        payment = 5
    else:
        payment = 0
    
    total = adoption + engagement + support + nps + payment
    
    if total >= 75:
        band = 'GREEN'
    elif total >= 50:
        band = 'YELLOW'
    else:
        band = 'RED'
    
    return pd.Series({
        'health_score': total,
        'health_band': band,
        'adoption_score': adoption,
        'engagement_score': engagement,
        'support_score': support,
        'nps_health_score': nps,
        'payment_score': payment
    })

# Apply health scoring
health_scores = df.apply(calculate_health_score, axis=1)
df = pd.concat([df, health_scores], axis=1)

# ─── ANALYSIS ───
print("\nHealth Band Distribution:")
print(df['health_band'].value_counts())

print("\nChurn Rate by Health Band:")
churn_by_band = df.groupby('health_band')['churned'].mean().round(2)
print(churn_by_band)

print("\nAverage Health Score by Industry:")
print(df.groupby('industry')['health_score'].mean().round(2))

# ─── SAVE SCORED DATA ───
os.makedirs('outputs', exist_ok=True)
df.to_csv('outputs/scored_customers.csv', index=False)
print("\nScored data saved to outputs/scored_customers.csv")

# ─── VISUALISATIONS ───
print("\nGenerating charts...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Customer Health & Churn Analysis', fontsize=16, fontweight='bold')

# Chart 1 - Health band distribution
colors = {'GREEN': '#1D9E75', 'YELLOW': '#EF9F27', 'RED': '#E24B4A'}
band_counts = df['health_band'].value_counts()
axes[0,0].bar(band_counts.index,
              band_counts.values,
              color=[colors[b] for b in band_counts.index])
axes[0,0].set_title('Health Band Distribution')
axes[0,0].set_xlabel('Health Band')
axes[0,0].set_ylabel('Number of Customers')

# Chart 2 - Churn rate by health band
churn_rate = df.groupby('health_band')['churned'].mean() * 100
axes[0,1].bar(churn_rate.index,
              churn_rate.values,
              color=[colors[b] for b in churn_rate.index])
axes[0,1].set_title('Churn Rate by Health Band')
axes[0,1].set_xlabel('Health Band')
axes[0,1].set_ylabel('Churn Rate (%)')

# Chart 3 - Health score distribution
axes[1,0].hist(df['health_score'], bins=10, color='#4338CA', edgecolor='white')
axes[1,0].set_title('Health Score Distribution')
axes[1,0].set_xlabel('Health Score')
axes[1,0].set_ylabel('Number of Customers')

# Chart 4 - Contract value vs health score
scatter_colors = [colors[b] for b in df['health_band']]
axes[1,1].scatter(df['contract_value'], df['health_score'],
                  c=scatter_colors, alpha=0.7, s=100)
axes[1,1].set_title('Contract Value vs Health Score')
axes[1,1].set_xlabel('Contract Value ($)')
axes[1,1].set_ylabel('Health Score')

plt.tight_layout()
plt.savefig('outputs/reports/health_analysis.png', dpi=150, bbox_inches='tight')
print("Charts saved to outputs/reports/health_analysis.png")

print("\n✅ Ingestion and health scoring complete!")
print(f"Total customers: {len(df)}")
print(f"Green accounts: {len(df[df['health_band']=='GREEN'])}")
print(f"Yellow accounts: {len(df[df['health_band']=='YELLOW'])}")
print(f"Red accounts: {len(df[df['health_band']=='RED'])}")
print(f"Overall churn rate: {df['churned'].mean()*100:.1f}%")
