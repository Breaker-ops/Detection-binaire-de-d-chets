import keras
import numpy as np

data = keras.datasets.fashion_mnist

(training_images, training_labels), (test_images, test_labels) = data.load_data()

labels = ["t-shirt/top", "trouser", "pullover", "dress", "coat", "sandals","shirt", "sneaker", "bag", "ankle boot"]

training_images = training_images.reshape(-1, 28 * 28)