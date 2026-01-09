import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


name = "Bit Breaker"
st.title("Application de distribution normale")
st.subheader(f"Auteur : { name }")
st.write(
    ("Cette application d'afficher l'histogramme d'une distribution normale."
     " L'utilisateur à la posibilité de varier le nombre de bits de l'histograme"
     " et de donner un titre aux graphiques")
)
data = np.random.normal(size=1000)
data = pd.DataFrame(data, columns=["Dist_norm"])

st.write(data.head())

st.write("Histogramme")
fig, ax = plt.subplots()
n_bins = st.number_input(
    label="Entrer le nombre de bins",
    min_value=10,
    max_value=30,
    value = 20
)

graph_title = st.text_input(
    label="Ecrire le titre de l'histogramme"
)


ax.hist(data["Dist_norm"], bins=n_bins)
plt.title(graph_title)
st.pyplot(fig)