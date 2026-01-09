from sklearn.datasets import fetch_california_housing
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from keras.layers import Dense
from keras.models import Sequential, load_model
from keras.optimizers import SGD
import numpy as np
scaler = StandardScaler()

data = fetch_california_housing(as_frame=True)

model = load_model("model_tf.keras")


test1 = np.array([
    [8.3014, 21.0, 6.238137, 0.971880, 2401.0, 2.109842, 37.86, -122.22]
])
test2 = np.array([
    [7.2574, 52.0, 8.288136, 1.073446, 496.0, 2.802260, 37.85, -122.24]
])
out = model.predict(test1)
out_vrai = 3.585

print(f"Real Price : {out_vrai * 10000} $ Precict Price : {out * 10000} $")
out = model.predict(test2)

out_vrai = 3.521

print(f"Real Price : {out_vrai * 10000} $ Predict Price : {out * 10000} $")