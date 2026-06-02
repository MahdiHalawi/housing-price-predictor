# 🏠 California Housing Price Predictor

**Predict median house values in California districts using regression models.**  
Built with scikit-learn – Linear Regression vs Random Forest.

---

## 📌 Project Overview

This is my fourth ML project, focusing on **regression** (continuous value prediction).  
Using the California Housing dataset (20,640 districts, 8 features), I compare two models:

- **Linear Regression** – baseline
- **Random Forest** – ensemble method

**Why this project?**  
- Transition from classification to regression  
- Learn regression metrics (MAE, RMSE, R²)  
- Feature engineering (optional)  
- Model comparison

---

## 📊 Results

| Model | MAE (dollars) | RMSE (dollars) | R² |
|-------|---------------|----------------|-----|
| Linear Regression | ~62,000 | ~98,000 | 0.5758 |
| Random Forest | ~46,000 | ~68,000 | 0.8051 |

> Random Forest significantly outperforms Linear Regression, capturing non‑linear patterns.

---

## 🧠 How It Works

1. Load dataset (built into scikit‑learn).
2. Split into 80% train / 20% test.
3. Train Linear Regression and Random Forest.
4. Evaluate using MAE, RMSE, R².
5. Save the better model (Random Forest) with joblib.

---

## 🛠️ Technologies

- Python 3.9+
- scikit-learn
- pandas, numpy, joblib

---

## 🚀 How to Run

```bash
git clone https://github.com/MAHDIHALAWI/housing-price-predictor.git
cd housing-price-predictor
pip install -r requirements.txt
python housing_predictor.py