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

model = Sequential([

    keras.layers.Conv2D(filters=64, kernel_size=(3, 3), padding='same', activation='relu', input_shape=(28, 28, 1)),
    keras.layers.MaxPooling2D(2, 2),
    keras.layers.Conv2D(filters=64, kernel_size=(3, 3), activation='relu'),
    keras.layers.MaxPooling2D(2, 2),

    keras.layers.Flatten(),


    Dense(units=256, activation='relu'),
    keras.layers.Dropout(0.5),
    Dense(units=128, activation="relu"),
    keras.layers.Dropout(0.3),
    Dense(units=10, activation='softmax')
])
model_chkp = keras.callbacks.ModelCheckpoint(filepath='mymodel.keras', monitor = 'val_accuracy', mode="max", save_best_only=True)
stop = keras.callbacks.EarlyStopping(monitor='val_accuracy', patience=4)
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
h = model.fit(training_images, training_labels, epochs=20, 
                validation_data=(test_images, test_labels),
                callbacks = [
                    model_chkp,
                    stop
                ]
)

print(h.summary)