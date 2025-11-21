# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 22:06:25 2025

@author: Ismail
"""




import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score


train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

print("Training Data Overview:")
print(train.head())



target = 'SalePrice'
y = train[target]


X = train.drop(columns=['Id', 'SalePrice'])




num_cols = X.select_dtypes(include=np.number).columns
cat_cols = X.select_dtypes(exclude=np.number).columns


X[num_cols] = X[num_cols].fillna(X[num_cols].median())


X[cat_cols] = X[cat_cols].fillna(X[cat_cols].mode().iloc[0])


X = pd.get_dummies(X, drop_first=True)


X = X.fillna(0)


X_train, X_valid, y_train, y_valid = train_test_split(
    X, y, test_size=0.2, random_state=42
)



model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_valid)

r2 = r2_score(y_valid, y_pred)
rmse = np.sqrt(mean_squared_error(y_valid, y_pred))

print("\n Linear Regression Performance:")
print("R² Score:", round(r2, 4))
print("RMSE:", round(rmse, 2))


ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
ridge_score = ridge.score(X_valid, y_valid)

lasso = Lasso(alpha=0.001)
lasso.fit(X_train, y_train)
lasso_score = lasso.score(X_valid, y_valid)

print("\n Regularization Results:")
print("Ridge R²:", round(ridge_score, 4))
print("Lasso R²:", round(lasso_score, 4))


plt.figure(figsize=(8,6))
sns.scatterplot(x=y_valid, y=y_pred)
plt.xlabel("Actual SalePrice")
plt.ylabel("Predicted SalePrice")
plt.title("Actual vs Predicted House Prices")
plt.show()


test_id = test['Id']
test = test.drop(columns=['Id'])


test_num_cols = test.select_dtypes(include=np.number).columns
test_cat_cols = test.select_dtypes(exclude=np.number).columns


for col in test_num_cols:
    if col in X.columns:
        test[col] = test[col].fillna(X[col].median())
    else:
        test[col] = test[col].fillna(test[col].median())


for col in test_cat_cols:
    if col in X.columns:
        test[col] = test[col].fillna(X[col].mode().iloc[0])
    else:
        test[col] = test[col].fillna(test[col].mode().iloc[0])


test = pd.get_dummies(test, drop_first=True)


test = test.reindex(columns=X.columns, fill_value=0)


test_pred = model.predict(test)


submission = pd.DataFrame({
    'Id': test_id,
    'SalePrice': test_pred
})

submission.to_csv('submission.csv', index=False)
print("\n Submission file 'submission.csv' created successfully!")

