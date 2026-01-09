import keras
from keras.layers import Dense
from keras.models import Sequential
from keras.optimizers import SGD


data = keras.datasets.fashion_mnist

(training_images, training_labels), (test_images, test_labels) = data.load_data()

training_labels = keras.utils.to_categorical(training_labels)
test_labels = keras.utils.to_categorical(test_labels)

print(training_images.shape, training_labels.shape)
training_images = training_images / 255
test_images = test_images / 255

training_images = training_images.reshape((-1, 28, 28, 1))
test_images = test_images.reshape((-1, 28, 28, 1))

model = keras.models.load_model('mymodel.keras')
prediction = model.predict(test_images[1])
print(prediction)