# House Price Prediction using Linear, Ridge & Lasso Regression

##  Description du Projet
Ce projet consiste à prédire le prix des maisons à partir d’un dataset `train.csv` et `test.csv`.  
Le modèle principal est une **régression linéaire**, et le projet explore également les modèles régularisés **Ridge** et **Lasso**.

---

##  Objectifs du Projet
- Préparer les données (gestion des valeurs manquantes, encodage des variables catégorielles)
- Séparer les données en **train/test**
- Entraîner un modèle de régression linéaire
- Évaluer les performances avec **R²** et **RMSE**
- Comparer les performances avec **Ridge** et **Lasso**
- Générer un fichier de **soumission** `submission.csv` pour les prédictions

---

##  Approche
1. Chargement et inspection des datasets `train.csv` et `test.csv`  
2. Séparation des features numériques et catégorielles  
3. Remplissage des valeurs manquantes :
   - Numériques → médiane  
   - Catégorielles → mode  
4. Encodage des variables catégorielles avec `pd.get_dummies`  
5. Split en **train/validation**  
6. Entraînement des modèles :  
   - Linear Regression  
   - Ridge Regression  
   - Lasso Regression  
7. Évaluation :  
   - R² Score  
   - RMSE  
8. Visualisation des prédictions (Actual vs Predicted)  
9. Génération du fichier de soumission `submission.csv`

---

##  Dataset
- `train.csv` : données d’entraînement avec les features et la target `SalePrice`  
- `test.csv` : données de test pour la soumission des prédictions  

---

##  Résultats
- R² et RMSE pour la régression linéaire  
- Comparaison avec Ridge et Lasso  
- Scatter plot Actual vs Predicted pour visualiser la qualité des prédictions  

---

##  Fichiers Principaux
- `main.py` — Script complet du modèle  
- `train.csv` & `test.csv` — Datasets  
- `submission.csv` — Prédictions finales  
- `README.md` — Documentation  

---

##  Auteur
Projet réalisé par **Chahboune Ismail**
