#Chargement et exploration des données
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Chargement
df = pd.read_csv('auto-mpg.csv')
print(df.head())
print(df.info())
print(df.describe())

# Prétraitement 
# Le dataset auto-mpg a souvent des '?' pour les valeurs manquantes dans 'horsepower'
df = df.replace('?', np.nan)
df['horsepower'] = pd.to_numeric(df['horsepower'])
df = df.dropna()
# Suppression de la colonne 'car name' (non numérique)
df = df.drop(columns=['car name'], errors='ignore')
print(df.shape)

#Régression linéaire simple (mpg ~ weight)
X_simple = df[['weight']]
y = df['mpg']

X_train, X_test, y_train, y_test = train_test_split(X_simple, y, test_size=0.2, random_state=42)

model_simple = LinearRegression()
model_simple.fit(X_train, y_train)

y_pred = model_simple.predict(X_test)

print(f"Coefficient (pente) : {model_simple.coef_[0]:.4f}")
print(f"Intercept : {model_simple.intercept_:.4f}")
print(f"MSE : {mean_squared_error(y_test, y_pred):.4f}")
print(f"R² : {r2_score(y_test, y_pred):.4f}")

# Visualisation
plt.scatter(X_test, y_test, color='blue', alpha=0.5, label='Valeurs réelles')
plt.plot(X_test, y_pred, color='red', label='Droite de régression')
plt.xlabel('Poids (weight)')
plt.ylabel('Consommation (mpg)')
plt.title('Régression Linéaire Simple : mpg ~ weight')
plt.legend()
plt.show()

# Régression linéaire multiple
features = ['cylinders', 'displacement', 'horsepower', 'weight', 'acceleration', 'model year', 'origin']
X_multi = df[features]
y = df['mpg']

X_train, X_test, y_train, y_test = train_test_split(X_multi, y, test_size=0.2, random_state=42)

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model_multi = LinearRegression()
model_multi.fit(X_train_scaled, y_train)

y_pred_multi = model_multi.predict(X_test_scaled)

print(f"MSE (multiple) : {mean_squared_error(y_test, y_pred_multi):.4f}")
print(f"R² (multiple) : {r2_score(y_test, y_pred_multi):.4f}")

# Coefficients
for feat, coef in zip(features, model_multi.coef_):
    print(f"  {feat}: {coef:.4f}")

#Visualisation des résidus
residus = y_test - y_pred_multi

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.scatter(y_pred_multi, residus, alpha=0.5)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Valeurs prédites')
plt.ylabel('Résidus')
plt.title('Résidus vs Valeurs prédites')

plt.subplot(1, 2, 2)
plt.hist(residus, bins=20, edgecolor='black')
plt.xlabel('Résidus')
plt.title('Distribution des résidus')

plt.tight_layout()
plt.show()



#PARTIE 2

# Chargement et exploration
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, roc_curve, auc)
import seaborn as sns

df2 = pd.read_csv('binary.csv')
print(df2.head())
print(df2['admit'].value_counts())
print(df2.describe())

#Préparation des données
X = df2[['gre', 'gpa', 'rank']]
y = df2['admit']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#Entraînement du modèle logistique
clf = LogisticRegression(random_state=42, max_iter=200)
clf.fit(X_train_scaled, y_train)

y_pred = clf.predict(X_test_scaled)
y_proba = clf.predict_proba(X_test_scaled)[:, 1]

#Évaluation du modèle
print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=['Non admis', 'Admis']))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Non admis', 'Admis'],
            yticklabels=['Non admis', 'Admis'])
plt.title('Matrice de Confusion')
plt.ylabel('Réel')
plt.xlabel('Prédit')
plt.show()


#Courbe ROC et AUC
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Courbe ROC (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Classifier aléatoire')
plt.xlabel('Taux de Faux Positifs (FPR)')
plt.ylabel('Taux de Vrais Positifs (TPR)')
plt.title('Courbe ROC — Régression Logistique')
plt.legend(loc='lower right')
plt.show()

print(f"AUC : {roc_auc:.4f}")


#Interprétation des coefficients
features = ['gre', 'gpa', 'rank']
for feat, coef in zip(features, clf.coef_[0]):
    odds_ratio = np.exp(coef)
    print(f"{feat}: coef={coef:.4f}, odds ratio={odds_ratio:.4f}")

