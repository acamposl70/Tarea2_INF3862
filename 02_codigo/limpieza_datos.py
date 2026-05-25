import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import make_column_transformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# cargamos los datos
df = pd.read_csv("../01_datos/bank.csv", sep = ";")

# eliminamos los que tienen saldo menor que 0
df = df.query("balance > 0").reset_index().drop(columns='index')

# balanceamos la muestra
df_no = df.query('y == "no"').sample(n = 1076, random_state=2026)
df = pd.concat([df.query('y == "yes"'), df_no]).sample(frac=1, random_state=42).reset_index(drop=True)

# Seleccionamos las columnas que son predictores de la variable respuesta
X = df.drop(columns = 'y')
y = df['y']

# creamos una variable dummy entorno 
y = pd.get_dummies(df['y'], drop_first = True)['yes']

# transformación de variables
# a conitnuacion creamos variables dummy para las variables categoricas
variables_categoricas = X.columns[X.dtypes == "object"]
variables_numericas   = X.columns[X.dtypes != "object"]
print("Variables categóricas:", variables_categoricas)
print("Variables numéricas  :", variables_numericas)


# Primero instanciamos las clases
one_hot = OneHotEncoder(drop='first')# Eliminamos la primera columna
scaler  = StandardScaler()
# Creamos transformer
#    (preprocesador, listado_de_variables)
transformer = make_column_transformer(
    (one_hot, variables_categoricas),          # Preprocesamiento para variables categóricas
    #(scaler,  variables_numericas),            # Preprocesamiento para variables numéricas
    remainder                 = "passthrough", # Para mantener las variables que no se transforman (restantes)
    verbose_feature_names_out = False          # evita que se agregue información sobre el tipo de preprocesamiento a los nombres de las variables nuevas.
)
# Aprendemos sobre el set de entrenamiento
transformer.fit(X)

X_full = pd.DataFrame(
    data    = transformer.transform(X).toarray(),# MUestra la matriz transformada
    columns = transformer.get_feature_names_out() # Pone nombre a las columnas
)

X_pred = X_full.sample(n=50, random_state=2026)
y_pred = y.loc[X_pred.index]

X_full = X_full.drop(X_pred.index)
y = y.drop(X_pred.index)

X_train, X_test, y_train, y_test = train_test_split(X_full, y, test_size = 0.3, random_state = 2026)    