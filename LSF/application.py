import streamlit as st
from keras.models import load_model
import numpy as np
from  PIL import Image
import cv2
from keras.preprocessing.image import img_to_array, load_img
@st.cache_data()
def load() :
    model_path = "waste_model.keras"
    model = load_model(model_path, compile=False)
    return model

model = load()

def predict(upload) :
    img = Image.open(upload)
    img = np.asarray(img)
    img_resize = cv2.resize(img, (224, 224))
    img_resize = np.expand_dims(img_resize, axis=0)
    pred = model.predict(img_resize)

    rec = pred[0][0]
    return rec
st.title("Poubelle Intelligente")

upload = st.file_uploader("Charger l'image de votre objet", type=['png', 'jpeg', 'jpg'])

c1, c2 = st.columns(2)
if upload : 
    rec = predict(upload)

    c1.image(Image.open(upload))
    if rec <= 0.5 :
        c2.write("Dechets Organiques")
    else :
        c2.write("Dechets Recyclables")