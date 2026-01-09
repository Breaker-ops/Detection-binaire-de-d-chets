from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import SGD
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
scaler = StandardScaler()

data = pd.read_csv("dataset_sante_diabete.csv")

X = data[["Age", "IMC", "Tension_Systolique", "Tension_Diastolique", "Glycemie", "Antecedents_Familiaux", "Activite_Physique"]]
Y = data[["Diabete"]]

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.25, random_state=0)

X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

model = Sequential([
    Dense(units=13, activation='sigmoid'),
    Dense(units=8, activation='sigmoid'),
    Dense(units=2, activation='sigmoid'),
    Dense(units=1)
])

model.compile(loss='mse', optimizer=SGD(learning_rate=0.01))
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))