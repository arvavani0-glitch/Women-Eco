# 👩‍💼 Women's Economic Mobility Prediction Model

A machine learning web application that predicts **female workforce participation rates** across countries using socioeconomic indicators.

Built as part of **Capstone 3** — a data science project combining social impact with ML modeling.

🔗 **Live App**: [your-app-link.streamlit.app](https://share.streamlit.io)

---

## 🎯 What This Project Does

- Combines 6 real-world datasets from the **World Bank** (2000–2022)
- Trains a **Random Forest Regression** model on 196 countries
- Predicts female labor force participation rate (%) given 5 key indicators
- Explains model decisions using **SHAP analysis**
- Compares participation trends across regions and countries

---

## 📊 Key Findings

| Factor | Importance | Direction |
|--------|-----------|-----------|
| Fertility rate | 27.3% | ↓ Higher fertility = lower participation |
| Girls' education | 26.7% | ↑ More education = more participation |
| Urban population | 26.2% | ↑ More urban = more participation |
| GDP per capita | 12.0% | ↑ Richer economy = slightly higher |
| Internet access | 7.9% | ↑ Least impactful factor |

**Model Performance**: R² = 0.65 | MAE = ±6.6%

---

## 🗂️ Dataset Sources

All data downloaded from [World Bank Open Data](https://data.worldbank.org):

| Dataset | Indicator Code |
|---------|---------------|
| Female labor force participation rate | SL.TLF.CACT.FE.ZS |
| Fertility rate (births per woman) | SP.DYN.TFRT.IN |
| GDP per capita (current USD) | NY.GDP.PCAP.CD |
| Girls' secondary school enrollment | SE.SEC.ENRR.FE |
| Individuals using the Internet | IT.NET.USER.ZS |
| Urban population % | SP.URB.TOTL.IN.ZS |

**Coverage**: 196 countries × 23 years (2000–2022) = ~4,500 rows

---

## 🧠 ML Pipeline

```
Raw CSVs (6 files)
       ↓
Data Cleaning & Reshaping
(wide → long format, drop aggregates)
       ↓
Merging on Country Code + Year
       ↓
Missing Value Handling
(country-level median fill)
       ↓
Feature Engineering
(log transform GDP)
       ↓
Train/Test Split (80/20)
       ↓
Random Forest Regressor (200 trees)
       ↓
SHAP Explainability Analysis
       ↓
Streamlit Web App
```

---

## 🚀 Run Locally

**1. Clone the repository**
```bash
git clone https://github.com/yourusername/womens-economic-mobility.git
cd womens-economic-mobility
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the app**
```bash
streamlit run app.py
```

App will open at `http://localhost:8501`

---

## 📁 Project Structure

```
womens-economic-mobility/
├── app.py                  ← Streamlit web application
├── data_processing.ipynb   ← Full ML notebook (cleaning → model)
├── rf_model.pkl            ← Trained Random Forest model
├── final_dataset.csv       ← Cleaned & merged dataset
├── requirements.txt        ← Python dependencies
└── README.md               ← You are here
```

---

## 🖥️ App Features

**🔮 Predictor Tab**
- Select from 12 preset countries or adjust manually
- 5 input sliders (fertility, education, urban %, GDP, internet)
- Live prediction with High / Medium / Low classification
- Contextual insights based on input values

**📊 Data Explorer Tab**
- Top 10 & Bottom 10 countries by female LFP (latest year)
- Multi-country trend lines (2000–2022)
- Feature correlation heatmap

**🧠 Model Insights Tab**
- Feature importance bar chart
- Actual vs Predicted scatter plot
- SHAP summary plot (direction + magnitude of each feature)
- Plain-language findings from the model

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.10 | Core language |
| Pandas & NumPy | Data processing |
| Scikit-learn | ML model (Random Forest) |
| SHAP | Model explainability |
| Matplotlib & Seaborn | Visualizations |
| Streamlit | Web application |

---

## 👤 Author

**Arwa** — Capstone 3 Project  
EduQuest Data Science Program

---

## 📄 License

This project uses publicly available data from the World Bank Open Data platform, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
