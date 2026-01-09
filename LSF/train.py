import keras
from keras.layers import Dense
from keras.models import Sequential
from keras.optimizers import SGD


data = keras.datasets.fashion_mnist

(training_images, training_labels), (test_images, test_labels) = data.load_data()

training_images = training_images.reshape(-1, 28 * 28)
test_images = test_images.reshape(-1, 28 * 28)

training_labels = keras.utils.to_categorical(training_labels)
test_labels = keras.utils.to_categorical(test_labels)

print(training_images.shape, training_labels.shape)
a_training_images = training_images / 255
a_test_images = test_images / 255

model = Sequential([
    Dense(units=784, activation="relu"),
    keras.layers.Dropout(0.3),
    Dense(units=168, activation="relu"),
    keras.layers.Dropout(0.3),
    Dense(units=10, activation='softmax')
])
model_chkp = keras.callbacks.ModelCheckpoint(filepath='zalendo.keras', monitor = 'val_accuracy', mode="max", save_best_only=True)
stop = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=2)
model.compile(loss='categorical_crossentropy', optimizer=SGD(learning_rate=0.01), metrics=['accuracy'])
h = model.fit(a_training_images, training_labels, epochs=5, 
                validation_data=(a_test_images, test_labels),
                callbacks = [
                    model_chkp,
                    stop
                ]
)
print('---------------------------------------------------')
print(h.history)