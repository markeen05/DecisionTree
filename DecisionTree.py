import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn import tree
import matplotlib.pyplot as plt
from pathlib import Path
import os

# 1. Load dataset
current_dir = Path(os.getcwd())
base_name = current_dir.name  # Nama folder project
print(f"Nama folder project: {current_dir}")
home_dir = Path.home()
csv_folder = current_dir / "AssetCSV"
csv_file = csv_folder / "enhanced_fever_medicine_recommendation.xlsx"
df = pd.read_excel(csv_file)

# 2. Tentukan kolom target
target = "Recommended_Medication"

# 3. Pisahkan fitur (X) dan label (y)
X = df.drop(columns=[target])
y = df[target]

# 4. Encode kolom yang kategorikal
encoder = LabelEncoder()

for col in X.columns:
    if X[col].dtype == "object":
        X[col] = encoder.fit_transform(X[col].astype(str))

y = encoder.fit_transform(y.astype(str))

# 5. Split data train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Buat model Decision Tree
model = DecisionTreeClassifier(
    criterion="entropy",      # Bisa "gini" atau "entropy"
    max_depth=5,              # Membatasi kedalaman supaya tidak overfitting
    random_state=42
)

# 7. Training model
model.fit(X_train, y_train)

# 8. Prediksi data test
y_pred = model.predict(X_test)

# 9. Evaluasi model
print("Akurasi Model:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 10. Prediksi manual (ambil baris pertama dataset)
contoh = X.iloc[0:1]
hasil = model.predict(contoh)
print("Hasil Prediksi Contoh:", hasil)

# 11. Optional: Visualisasi Decision Tree
plt.figure(figsize=(20,10))
tree.plot_tree(model, feature_names=X.columns, filled=True, fontsize=8)
plt.show()