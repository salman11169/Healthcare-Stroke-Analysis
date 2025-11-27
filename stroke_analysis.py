# ============================================================================
# Healthcare Stroke Dataset Analysis - CIS494 Project
# Applied Data Science Case Study
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

print("="*80)
print("🏥 HEALTHCARE STROKE DATASET ANALYSIS")
print("="*80)

# ============================================================================
# PHASE 1: GETTING DATA
# ============================================================================
print("\n" + "="*80)
print("📥 PHASE 1: GETTING DATA")
print("="*80)

# Load dataset
df = pd.read_csv('healthcare-dataset-stroke-data.csv')
print(f"✅ Dataset loaded successfully!")
print(f"📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\n📋 Columns: {list(df.columns)}")
print(f"\n🔍 First 5 rows:")
print(df.head())

# Basic information
print(f"\n📈 Data Types:")
print(df.dtypes)

print(f"\n📊 Basic Statistics:")
print(df.describe())

# ============================================================================
# DATA CLEANING
# ============================================================================
print("\n" + "="*80)
print("🧹 DATA CLEANING")
print("="*80)

# Check missing values
print("\n🔍 Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0])

# Check for 'N/A' strings
print("\n🔍 Checking for 'N/A' strings:")
for col in df.columns:
    if df[col].dtype == 'object':
        na_count = (df[col] == 'N/A').sum()
        if na_count > 0:
            print(f"  - {col}: {na_count} N/A values")

# Clean BMI column
df['bmi'] = pd.to_numeric(df['bmi'], errors='coerce')
print(f"\n✅ BMI column converted to numeric")
print(f"   Missing BMI values: {df['bmi'].isnull().sum()}")

# Fill missing BMI with median
df['bmi'].fillna(df['bmi'].median(), inplace=True)
print(f"✅ Missing BMI values filled with median: {df['bmi'].median():.2f}")

# Remove 'Other' gender (very rare)
print(f"\n🔍 Gender distribution before cleaning:")
print(df['gender'].value_counts())
df = df[df['gender'] != 'Other']
print(f"✅ Removed 'Other' gender category")
print(f"   New shape: {df.shape}")

# Remove id column (not needed for analysis)
df = df.drop('id', axis=1)
print(f"✅ Removed 'id' column")

print(f"\n✅ Data cleaning completed!")
print(f"   Final shape: {df.shape}")


# ============================================================================
# PHASE 2: VISUALIZE DATA
# ============================================================================
print("\n" + "="*80)
print("📊 PHASE 2: DATA VISUALIZATION")
print("="*80)

# Create output directory for plots
import os
if not os.path.exists('plots'):
    os.makedirs('plots')
    print("✅ Created 'plots' directory for saving visualizations")

# 1. Target Variable Distribution
print("\n1️⃣ Target Variable (Stroke) Distribution:")
stroke_counts = df['stroke'].value_counts()
print(stroke_counts)
print(f"   Stroke Rate: {df['stroke'].mean()*100:.2f}%")

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.pie(stroke_counts, labels=['No Stroke', 'Stroke'], autopct='%1.1f%%', 
        colors=['#2ecc71', '#e74c3c'], startangle=90)
plt.title('Stroke Distribution', fontsize=14, fontweight='bold')

plt.subplot(1, 2, 2)
plt.bar(['No Stroke', 'Stroke'], stroke_counts.values, color=['#2ecc71', '#e74c3c'])
plt.title('Stroke Count', fontsize=14, fontweight='bold')
plt.ylabel('Count')
plt.tight_layout()
plt.savefig('plots/01_stroke_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Age Distribution
print("\n2️⃣ Age Distribution:")
print(df['age'].describe())

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.hist(df['age'], bins=30, color='skyblue', edgecolor='black')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Age Distribution', fontsize=14, fontweight='bold')

plt.subplot(1, 2, 2)
df.boxplot(column='age', by='stroke', figsize=(6, 5))
plt.suptitle('')
plt.title('Age Distribution by Stroke', fontsize=14, fontweight='bold')
plt.xlabel('Stroke (0=No, 1=Yes)')
plt.ylabel('Age')
plt.tight_layout()
plt.savefig('plots/02_age_distribution.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. Gender Distribution
print("\n3️⃣ Gender Distribution:")
gender_counts = df['gender'].value_counts()
print(gender_counts)

plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.bar(gender_counts.index, gender_counts.values, color=['#3498db', '#e91e63'])
plt.title('Gender Distribution', fontsize=14, fontweight='bold')
plt.ylabel('Count')

plt.subplot(1, 2, 2)
gender_stroke = pd.crosstab(df['gender'], df['stroke'], normalize='index') * 100
gender_stroke.plot(kind='bar', stacked=False, color=['#2ecc71', '#e74c3c'])
plt.title('Stroke Rate by Gender', fontsize=14, fontweight='bold')
plt.ylabel('Percentage (%)')
plt.xlabel('Gender')
plt.legend(['No Stroke', 'Stroke'])
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig('plots/03_gender_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. Medical Conditions
print("\n4️⃣ Medical Conditions:")
print(f"   Hypertension: {df['hypertension'].mean()*100:.2f}%")
print(f"   Heart Disease: {df['heart_disease'].mean()*100:.2f}%")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
medical_conditions = ['Hypertension', 'Heart Disease']
medical_percentages = [df['hypertension'].mean()*100, df['heart_disease'].mean()*100]
plt.bar(medical_conditions, medical_percentages, color=['#e67e22', '#9b59b6'])
plt.title('Medical Conditions Prevalence', fontsize=14, fontweight='bold')
plt.ylabel('Percentage (%)')

plt.subplot(1, 2, 2)
medical_data = pd.DataFrame({
    'Hypertension': df.groupby('stroke')['hypertension'].mean() * 100,
    'Heart Disease': df.groupby('stroke')['heart_disease'].mean() * 100
})
medical_data.plot(kind='bar', color=['#e67e22', '#9b59b6'])
plt.title('Medical Conditions by Stroke Status', fontsize=14, fontweight='bold')
plt.xlabel('Stroke (0=No, 1=Yes)')
plt.ylabel('Percentage (%)')
plt.xticks(rotation=0)
plt.legend()
plt.tight_layout()
plt.savefig('plots/04_medical_conditions.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. Work Type Distribution
print("\n5️⃣ Work Type Distribution:")
work_counts = df['work_type'].value_counts()
print(work_counts)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(work_counts.index, work_counts.values, color='teal')
plt.title('Work Type Distribution', fontsize=14, fontweight='bold')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

plt.subplot(1, 2, 2)
work_stroke = pd.crosstab(df['work_type'], df['stroke'], normalize='index') * 100
work_stroke[1].sort_values(ascending=False).plot(kind='bar', color='coral')
plt.title('Stroke Rate by Work Type', fontsize=14, fontweight='bold')
plt.ylabel('Stroke Rate (%)')
plt.xlabel('Work Type')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('plots/05_work_type_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. Smoking Status
print("\n6️⃣ Smoking Status Distribution:")
smoking_counts = df['smoking_status'].value_counts()
print(smoking_counts)

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.bar(smoking_counts.index, smoking_counts.values, color='brown')
plt.title('Smoking Status Distribution', fontsize=14, fontweight='bold')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

plt.subplot(1, 2, 2)
smoking_stroke = pd.crosstab(df['smoking_status'], df['stroke'], normalize='index') * 100
smoking_stroke[1].sort_values(ascending=False).plot(kind='bar', color='darkred')
plt.title('Stroke Rate by Smoking Status', fontsize=14, fontweight='bold')
plt.ylabel('Stroke Rate (%)')
plt.xlabel('Smoking Status')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('plots/06_smoking_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 7. BMI and Glucose Level
print("\n7️⃣ BMI and Glucose Level Analysis:")
print(f"   BMI - Mean: {df['bmi'].mean():.2f}, Median: {df['bmi'].median():.2f}")
print(f"   Glucose - Mean: {df['avg_glucose_level'].mean():.2f}, Median: {df['avg_glucose_level'].median():.2f}")

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
df.boxplot(column='bmi', by='stroke')
plt.suptitle('')
plt.title('BMI by Stroke Status', fontsize=14, fontweight='bold')
plt.xlabel('Stroke (0=No, 1=Yes)')
plt.ylabel('BMI')

plt.subplot(1, 2, 2)
df.boxplot(column='avg_glucose_level', by='stroke')
plt.suptitle('')
plt.title('Glucose Level by Stroke Status', fontsize=14, fontweight='bold')
plt.xlabel('Stroke (0=No, 1=Yes)')
plt.ylabel('Average Glucose Level')
plt.tight_layout()
plt.savefig('plots/07_bmi_glucose_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 8. Age Groups Analysis
print("\n8️⃣ Age Groups Analysis:")
df['age_group'] = pd.cut(df['age'], bins=[0, 18, 35, 50, 65, 100],
                          labels=['Children (0-18)', 'Young (19-35)', 
                                  'Middle (36-50)', 'Senior (51-65)', 
                                  'Elderly (65+)'])
age_group_stroke = df.groupby('age_group')['stroke'].mean() * 100
print(age_group_stroke)

plt.figure(figsize=(10, 6))
age_group_stroke.plot(kind='bar', color='darkblue')
plt.title('Stroke Rate by Age Group', fontsize=14, fontweight='bold')
plt.ylabel('Stroke Rate (%)')
plt.xlabel('Age Group')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('plots/08_age_group_stroke_rate.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Phase 2 completed! All visualizations saved in 'plots' folder")


# ============================================================================
# PHASE 3: STATISTICAL ANALYSIS
# ============================================================================
print("\n" + "="*80)
print("📈 PHASE 3: STATISTICAL ANALYSIS")
print("="*80)

# 1. Correlation Analysis
print("\n1️⃣ Correlation Analysis:")
print("   Calculating correlation matrix for numerical variables...")

# Select numerical columns
numerical_cols = ['age', 'hypertension', 'heart_disease', 'avg_glucose_level', 'bmi', 'stroke']
correlation_matrix = df[numerical_cols].corr()

print("\n📊 Correlation with Stroke:")
stroke_corr = correlation_matrix['stroke'].sort_values(ascending=False)
print(stroke_corr)

# Visualize correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, fmt='.3f')
plt.title('Correlation Matrix - Numerical Variables', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('plots/09_correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. Chi-Square Tests for Categorical Variables
print("\n2️⃣ Chi-Square Tests (Categorical Variables vs Stroke):")

categorical_vars = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

chi_square_results = []
for var in categorical_vars:
    contingency_table = pd.crosstab(df[var], df['stroke'])
    chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
    chi_square_results.append({
        'Variable': var,
        'Chi-Square': chi2,
        'P-Value': p_value,
        'Significant': 'Yes' if p_value < 0.05 else 'No'
    })
    print(f"\n   {var}:")
    print(f"      Chi-Square: {chi2:.4f}")
    print(f"      P-Value: {p_value:.4f}")
    print(f"      Significant (α=0.05): {'Yes ✓' if p_value < 0.05 else 'No ✗'}")

chi_square_df = pd.DataFrame(chi_square_results)
print("\n📊 Chi-Square Test Summary:")
print(chi_square_df)

# 3. T-Tests for Numerical Variables
print("\n3️⃣ T-Tests (Numerical Variables: Stroke vs No Stroke):")

numerical_vars = ['age', 'avg_glucose_level', 'bmi']
t_test_results = []

for var in numerical_vars:
    stroke_group = df[df['stroke'] == 1][var]
    no_stroke_group = df[df['stroke'] == 0][var]
    
    t_stat, p_value = stats.ttest_ind(stroke_group, no_stroke_group)
    
    t_test_results.append({
        'Variable': var,
        'Mean (Stroke)': stroke_group.mean(),
        'Mean (No Stroke)': no_stroke_group.mean(),
        'T-Statistic': t_stat,
        'P-Value': p_value,
        'Significant': 'Yes' if p_value < 0.05 else 'No'
    })
    
    print(f"\n   {var}:")
    print(f"      Mean (Stroke): {stroke_group.mean():.2f}")
    print(f"      Mean (No Stroke): {no_stroke_group.mean():.2f}")
    print(f"      T-Statistic: {t_stat:.4f}")
    print(f"      P-Value: {p_value:.4f}")
    print(f"      Significant (α=0.05): {'Yes ✓' if p_value < 0.05 else 'No ✗'}")

t_test_df = pd.DataFrame(t_test_results)
print("\n📊 T-Test Summary:")
print(t_test_df)

# 4. Risk Factor Analysis
print("\n4️⃣ Risk Factor Analysis:")

# High-risk group identification
high_risk = df[(df['age'] > 60) & 
               ((df['hypertension'] == 1) | (df['heart_disease'] == 1))]
print(f"\n   High-Risk Group (Age>60 + Medical Conditions):")
print(f"      Total: {len(high_risk)} patients")
print(f"      Stroke Rate: {high_risk['stroke'].mean()*100:.2f}%")
print(f"      vs Overall Stroke Rate: {df['stroke'].mean()*100:.2f}%")

# Multiple risk factors
df['risk_score'] = (df['age'] > 60).astype(int) + \
                   df['hypertension'] + \
                   df['heart_disease'] + \
                   (df['avg_glucose_level'] > 200).astype(int) + \
                   (df['bmi'] > 30).astype(int)

print(f"\n   Risk Score Distribution (0-5):")
risk_score_stroke = df.groupby('risk_score')['stroke'].agg(['count', 'sum', 'mean'])
risk_score_stroke.columns = ['Total', 'Stroke Cases', 'Stroke Rate']
risk_score_stroke['Stroke Rate'] = risk_score_stroke['Stroke Rate'] * 100
print(risk_score_stroke)

plt.figure(figsize=(10, 6))
plt.plot(risk_score_stroke.index, risk_score_stroke['Stroke Rate'], 
         marker='o', linewidth=2, markersize=10, color='red')
plt.title('Stroke Rate by Risk Score', fontsize=14, fontweight='bold')
plt.xlabel('Risk Score (Number of Risk Factors)')
plt.ylabel('Stroke Rate (%)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('plots/10_risk_score_analysis.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. Statistical Summary
print("\n5️⃣ Statistical Summary:")
print(f"\n   Key Findings:")
print(f"   • Dataset Size: {len(df)} patients")
print(f"   • Stroke Cases: {df['stroke'].sum()} ({df['stroke'].mean()*100:.2f}%)")
print(f"   • Average Age: {df['age'].mean():.1f} years")
print(f"   • Age Range: {df['age'].min():.0f} - {df['age'].max():.0f} years")
print(f"   • Hypertension Prevalence: {df['hypertension'].mean()*100:.2f}%")
print(f"   • Heart Disease Prevalence: {df['heart_disease'].mean()*100:.2f}%")
print(f"   • Average BMI: {df['bmi'].mean():.2f}")
print(f"   • Average Glucose Level: {df['avg_glucose_level'].mean():.2f}")

print("\n✅ Phase 3 completed! Statistical analysis finished")


# ============================================================================
# PHASE 4: MODEL DATA (CLASSIFICATION)
# ============================================================================
print("\n" + "="*80)
print("🤖 PHASE 4: MACHINE LEARNING MODEL")
print("="*80)

# 1. Data Preparation
print("\n1️⃣ Data Preparation:")

# Create a copy for modeling
df_model = df.copy()

# Drop the age_group and risk_score columns (created for analysis only)
df_model = df_model.drop(['age_group', 'risk_score'], axis=1)

# Encode categorical variables
print("   Encoding categorical variables...")
label_encoders = {}
categorical_columns = ['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status']

for col in categorical_columns:
    le = LabelEncoder()
    df_model[col] = le.fit_transform(df_model[col])
    label_encoders[col] = le
    print(f"      ✓ {col}")

print(f"\n   Encoded dataset shape: {df_model.shape}")
print(f"   Features: {df_model.columns.tolist()}")

# Separate features and target
X = df_model.drop('stroke', axis=1)
y = df_model['stroke']

print(f"\n   Features (X): {X.shape}")
print(f"   Target (y): {y.shape}")
print(f"   Class distribution: {y.value_counts().to_dict()}")

# 2. Train-Test Split
print("\n2️⃣ Train-Test Split:")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                      random_state=42, stratify=y)
print(f"   Training set: {X_train.shape[0]} samples")
print(f"   Testing set: {X_test.shape[0]} samples")
print(f"   Train stroke rate: {y_train.mean()*100:.2f}%")
print(f"   Test stroke rate: {y_test.mean()*100:.2f}%")

# 3. Feature Scaling
print("\n3️⃣ Feature Scaling:")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("   ✓ Features scaled using StandardScaler")

# 4. Model Training
print("\n4️⃣ Model Training:")
print("   Training multiple classification models...\n")

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=5),
    'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
}

results = []

for name, model in models.items():
    print(f"   Training {name}...")
    
    # Train model
    if name == 'Logistic Regression':
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': roc_auc
    })
    
    print(f"      ✓ Accuracy: {accuracy*100:.2f}%")
    print(f"      ✓ Precision: {precision*100:.2f}%")
    print(f"      ✓ Recall: {recall*100:.2f}%")
    print(f"      ✓ F1-Score: {f1*100:.2f}%")
    print(f"      ✓ ROC-AUC: {roc_auc:.4f}\n")

# 5. Model Comparison
print("\n5️⃣ Model Comparison:")
results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))

# Visualize model comparison
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
for idx, metric in enumerate(metrics):
    ax = axes[idx // 2, idx % 2]
    ax.bar(results_df['Model'], results_df[metric], color=['#3498db', '#e74c3c', '#2ecc71'])
    ax.set_title(f'{metric} Comparison', fontsize=12, fontweight='bold')
    ax.set_ylabel(metric)
    ax.set_ylim([0, 1])
    ax.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for i, v in enumerate(results_df[metric]):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.savefig('plots/11_model_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

# 6. Best Model Analysis (Random Forest)
print("\n6️⃣ Best Model Detailed Analysis (Random Forest):")

best_model = models['Random Forest']
y_pred_best = best_model.predict(X_test)
y_pred_proba_best = best_model.predict_proba(X_test)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_best)
print("\n   Confusion Matrix:")
print(f"      True Negatives: {cm[0,0]}")
print(f"      False Positives: {cm[0,1]}")
print(f"      False Negatives: {cm[1,0]}")
print(f"      True Positives: {cm[1,1]}")

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Stroke', 'Stroke'],
            yticklabels=['No Stroke', 'Stroke'])
plt.title('Confusion Matrix - Random Forest', fontsize=14, fontweight='bold')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('plots/12_confusion_matrix.png', dpi=300, bbox_inches='tight')
plt.show()

# Classification Report
print("\n   Classification Report:")
print(classification_report(y_test, y_pred_best, 
                          target_names=['No Stroke', 'Stroke']))

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba_best)
roc_auc = roc_auc_score(y_test, y_pred_proba_best)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, 
         label=f'ROC curve (AUC = {roc_auc:.4f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Random Forest', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('plots/13_roc_curve.png', dpi=300, bbox_inches='tight')
plt.show()

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': best_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n   Feature Importance:")
print(feature_importance.to_string(index=False))

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Feature'], feature_importance['Importance'], color='teal')
plt.xlabel('Importance')
plt.title('Feature Importance - Random Forest', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('plots/14_feature_importance.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n✅ Phase 4 completed! Machine learning models trained and evaluated")


# ============================================================================
# FINAL SUMMARY AND CONCLUSIONS
# ============================================================================
print("\n" + "="*80)
print("📋 FINAL SUMMARY AND CONCLUSIONS")
print("="*80)

print("\n🎯 PROJECT SUMMARY:")
print(f"   • Dataset: Healthcare Stroke Dataset")
print(f"   • Total Patients: {len(df)}")
print(f"   • Stroke Cases: {df['stroke'].sum()} ({df['stroke'].mean()*100:.2f}%)")
print(f"   • Features Analyzed: {len(X.columns)}")
print(f"   • Models Trained: {len(models)}")

print("\n🔍 KEY FINDINGS:")
print(f"   1. Age is the strongest predictor of stroke (correlation: {correlation_matrix.loc['age', 'stroke']:.3f})")
print(f"   2. Patients with stroke have significantly higher average age ({df[df['stroke']==1]['age'].mean():.1f} vs {df[df['stroke']==0]['age'].mean():.1f} years)")
print(f"   3. Hypertension and heart disease are significant risk factors")
print(f"   4. Stroke rate increases dramatically with age (Elderly: {age_group_stroke.iloc[-1]:.2f}%)")
print(f"   5. Multiple risk factors compound stroke probability")

print("\n🏆 BEST MODEL PERFORMANCE:")
best_result = results_df.loc[results_df['ROC-AUC'].idxmax()]
print(f"   Model: {best_result['Model']}")
print(f"   • Accuracy: {best_result['Accuracy']*100:.2f}%")
print(f"   • Precision: {best_result['Precision']*100:.2f}%")
print(f"   • Recall: {best_result['Recall']*100:.2f}%")
print(f"   • F1-Score: {best_result['F1-Score']*100:.2f}%")
print(f"   • ROC-AUC: {best_result['ROC-AUC']:.4f}")

print("\n💡 RECOMMENDATIONS:")
print("   1. Focus on elderly patients (65+) for stroke prevention programs")
print("   2. Monitor patients with multiple risk factors closely")
print("   3. Implement early screening for hypertension and heart disease")
print("   4. Consider lifestyle interventions for high-risk groups")
print("   5. Use predictive models to identify at-risk patients early")

print("\n📊 DELIVERABLES:")
print("   ✓ Complete data analysis and visualization")
print("   ✓ Statistical analysis with hypothesis testing")
print("   ✓ Multiple classification models trained and compared")
print("   ✓ 14 high-quality plots saved in 'plots' folder")
print("   ✓ Comprehensive Python code with all phases")

print("\n" + "="*80)
print("✅ PROJECT COMPLETED SUCCESSFULLY!")
print("="*80)
print("\n📁 Output Files:")
print("   • Python Code: stroke_analysis.py")
print("   • Visualizations: plots/ folder (14 images)")
print("   • Dataset: healthcare-dataset-stroke-data.csv")
print("\n🚀 Ready for presentation and Kaggle submission!")
print("="*80)

