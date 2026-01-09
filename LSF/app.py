import gradio as gr
import keras
import numpy as np

model = keras.models.load_model("waste_model.keras")

labels = ["Recyclable", "Organique"]

def predict(img):
    img = img.resize((224, 224))
    img = np.array(img) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = model.predict(img)[0]
    return {labels[i]: float(pred[i]) for i in range(len(labels))}

demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs=gr.Label(),
    title="Waste Classification Model"
)

demo.launch()
