# analysis.py
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")  # Prevents GUI popup windows

# ----------------------------------------
# 1️⃣ LOAD DATA
# ----------------------------------------
df = pd.read_csv("heart_disease.csv")

print("\n✅ Data loaded successfully!")
print(df.head())
print("\n📏 Shape of data:", df.shape)

# ----------------------------------------
# 2️⃣ DATA CLEANING
# ----------------------------------------

print("\n🧹 Starting data cleaning...")

# ✅ Standardize column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
print("🧩 Cleaned column names:", df.columns.tolist())

# ✅ Check for duplicates
duplicates = df.duplicated().sum()
print(f"🔁 Duplicates found: {duplicates}")
if duplicates > 0:
    df = df.drop_duplicates()
    print("✅ Duplicates removed!")

# ✅ Check for missing values
missing = df.isnull().sum()
print("\n🚫 Missing values per column:\n", missing)

# If any missing values exist, fill numeric with median (safe choice)
numeric_cols = df.select_dtypes(include=["float64", "int64"]).columns
for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)
        print(f"🔧 Filled missing values in '{col}' with median")

# ✅ Display data types after cleaning
print("\n🧾 Data types after cleaning:")
print(df.dtypes)

# ✅ Basic stats
print("\n📊 Summary statistics:")
print(df.describe())

# ----------------------------------------
# 3️⃣ VISUALIZATION SECTION
# ----------------------------------------

# Target Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="target", data=df, palette="viridis")
plt.title("Heart Disease Distribution (Target Variable)")
plt.savefig("target_distribution.png")
print("📊 Saved: target_distribution.png")

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
print("🔥 Saved: correlation_heatmap.png")

# Age vs Cholesterol
plt.figure(figsize=(8, 5))
sns.scatterplot(x="age", y="cholesterol", hue="target", data=df, palette="coolwarm")
plt.title("Age vs Cholesterol (Colored by Heart Disease)")
plt.savefig("age_vs_chol.png")
print("💓 Saved: age_vs_chol.png")

# Max Heart Rate vs Target
plt.figure(figsize=(6, 4))
sns.boxplot(x="target", y="max_heart_rate", data=df, palette="mako")
plt.title("Max Heart Rate by Heart Disease Presence")
plt.savefig("max_heart_rate_vs_target.png")
print("❤️ Saved: max_heart_rate_vs_target.png")

# Sex vs Heart Disease
plt.figure(figsize=(6, 4))
sns.countplot(x="sex", hue="target", data=df, palette="cubehelix")
plt.title("Heart Disease by Sex")
plt.savefig("sex_vs_target.png")
print("🚻 Saved: sex_vs_target.png")

print("\n🎯 Analysis and Cleaning completed successfully!")
