from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from data_prep import load_data
raw = pd.read_csv(ROOT/"data"/"WA_Fn-UseC_-Telco-Customer-Churn.csv")
df = load_data()
out = ROOT/"reports"/"figures"
out.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid")
print("Dimensions brutes :", raw.shape)
print("Dimensions nettoyées :", df.shape)
print("Valeurs vides TotalCharges :", (raw.TotalCharges.astype(str).str.strip()=="").sum())
print(df.Churn.value_counts())
def save(filename):
    plt.tight_layout()
    plt.savefig(out / filename, dpi=150, bbox_inches="tight")
    plt.close()
plt.figure(figsize=(7,5)); sns.countplot(data=raw, x="Churn")
plt.title("Distribution de Churn"); save("01_churn.png")
for col, name in [("Contract","02_contract.png"),("PaymentMethod","03_payment.png"),("InternetService","04_internet.png")]:
    tab = pd.crosstab(raw[col], raw["Churn"], normalize="index")*100
    tab.plot(kind="bar", figsize=(10,5), title=f"Taux de Churn selon {col}")
    plt.ylabel("Pourcentage (%)"); plt.xticks(rotation=20, ha="right"); save(name)
plt.figure(figsize=(8,5))
sns.boxplot(data=df.assign(ChurnLabel=df.Churn.map({0:"No",1:"Yes"})), x="ChurnLabel", y="tenure")
plt.title("Ancienneté selon Churn"); save("05_tenure.png")
corr=df[["tenure","MonthlyCharges","TotalCharges","SeniorCitizen","Churn"]].corr()
plt.figure(figsize=(8,6)); sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Matrice de corrélation"); save("06_correlation.png")
print("Graphiques sauvegardés dans reports/figures")
