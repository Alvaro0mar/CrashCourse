import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

np.random.seed(42)

n = 100
temperatura = np.random.uniform(20, 40, n)
nutrientes = np.random.uniform(1, 10, n)

od600 = 0.15 * temperatura + 0.4 * nutrientes + np.random.normal(0, 1, n)

datos = pd.DataFrame({
    "temperatura": temperatura,
    "nutrientes": nutrientes,
    "od600": od600})

print(datos.head(10))

X = datos[["temperatura", "nutrientes"]]
y = datos["od600"]

X_entrenar, X_probar, y_entrenar, y_probar = train_test_split(
    X, y, test_size=0.2, random_state=42)

print("Datos para entrenar:", X_entrenar.shape[0])
print("Datos para probar:", X_probar.shape[0])

modelo = LinearRegression()
modelo.fit(X_entrenar, y_entrenar)

print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

predicciones = modelo.predict(X_probar)

comparacion = pd.DataFrame({
    "Real": y_probar,
    "Predicción": predicciones})
print(comparacion.head(10))
