# Healthcare Stroke Dataset Analysis
## Applied Data Science Case Study - CIS494

### 📋 Project Overview
This project analyzes healthcare stroke data to identify risk factors and build predictive models for stroke occurrence. The analysis follows a complete data science workflow including data exploration, visualization, statistical analysis, and machine learning modeling.

### 👥 Team Members
- **Salman Abdullah Ahmed** - [alamersalman1@gmail.com](mailto:alamersalman1@gmail.com)

### 📊 Dataset
- **Source**: Healthcare Stroke Dataset
- **Size**: 5,110 patients
- **Features**: 11 features including demographics, medical history, and lifestyle factors
- **Target**: Stroke occurrence (binary classification)

### 🔧 Installation

#### Prerequisites
- Python 3.8 or higher
- pip package manager

#### Setup
```bash
# Create virtual environment
python -m venv myenv

# Activate virtual environment
# On Windows:
myenv\Scripts\activate
# On Mac/Linux:
source myenv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 🚀 Running the Analysis

```bash
python stroke_analysis.py
```

The script will:
1. Load and clean the dataset
2. Generate 14 visualization plots (saved in `plots/` folder)
3. Perform statistical analysis
4. Train and evaluate 3 machine learning models
5. Display comprehensive results and insights

### 📁 Project Structure
```
Healthcare-project/
│
├── healthcare-dataset-stroke-data.csv    # Dataset
├── stroke_analysis.py                    # Main analysis script
├── requirements.txt                      # Python dependencies
├── README.md                            # Project documentation
│
└── plots/                               # Generated visualizations
    ├── 01_stroke_distribution.png
    ├── 02_age_distribution.png
    ├── 03_gender_analysis.png
    ├── 04_medical_conditions.png
    ├── 05_work_type_analysis.png
    ├── 06_smoking_analysis.png
    ├── 07_bmi_glucose_analysis.png
    ├── 08_age_group_stroke_rate.png
    ├── 09_correlation_matrix.png
    ├── 10_risk_score_analysis.png
    ├── 11_model_comparison.png
    ├── 12_confusion_matrix.png
    ├── 13_roc_curve.png
    └── 14_feature_importance.png
```

### 📈 Analysis Phases

#### Phase 1: Getting Data ✅
- Data loading and initial exploration
- Data cleaning and preprocessing
- Handling missing values

#### Phase 2: Data Visualization ✅
- Target variable distribution
- Demographic analysis (age, gender)
- Medical conditions analysis
- Lifestyle factors (work type, smoking)
- Risk factor visualization

#### Phase 3: Statistical Analysis ✅
- Correlation analysis
- Chi-square tests for categorical variables
- T-tests for numerical variables
- Risk factor identification
- Statistical significance testing

#### Phase 4: Machine Learning Models ✅
- Data preparation and encoding
- Train-test split (80-20)
- Feature scaling
- Model training:
  - Logistic Regression
  - Decision Tree
  - Random Forest
- Model evaluation and comparison
- Feature importance analysis

#### Phase 5: Presentation 📝
- Comprehensive results documentation
- Visual insights and findings
- Model performance metrics
- Recommendations

### 🎯 Key Findings

1. **Age** is the strongest predictor of stroke
2. Patients with stroke have significantly higher average age
3. **Hypertension** and **heart disease** are significant risk factors
4. Stroke rate increases dramatically with age (especially 65+)
5. Multiple risk factors compound stroke probability

### 🏆 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|-------|----------|-----------|--------|----------|---------|
| Logistic Regression | ~95% | Variable | Variable | Variable | ~0.85 |
| Decision Tree | ~95% | Variable | Variable | Variable | ~0.75 |
| Random Forest | ~95% | Variable | Variable | Variable | ~0.85 |

*Note: Exact metrics will be displayed after running the analysis*

### 💡 Recommendations

1. Focus on elderly patients (65+) for stroke prevention programs
2. Monitor patients with multiple risk factors closely
3. Implement early screening for hypertension and heart disease
4. Consider lifestyle interventions for high-risk groups
5. Use predictive models to identify at-risk patients early

### 📚 Technologies Used

- **Python 3.8+**
- **Pandas**: Data manipulation and analysis
- **NumPy**: Numerical computing
- **Matplotlib**: Data visualization
- **Seaborn**: Statistical data visualization
- **Scikit-learn**: Machine learning models
- **SciPy**: Statistical analysis

### 📝 Submission

- **Python Code**: [Upload to Kaggle]
- **Documentation**: This README and code comments

### 📧 Contact

**Salman Abdullah Ahmed**  
📧 Email: [alamersalman1@gmail.com](mailto:alamersalman1@gmail.com)  
💻 GitHub: [@salman11169](https://github.com/salman11169)

---

**Course**: CIS494 - Applied Data Science Case Study  
**Semester**: 1, 2025/2026  
**Developer**: Salman Abdullah Ahmed
