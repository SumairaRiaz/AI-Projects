import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt
import numpy as np

 (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()

 
x_train, x_test = x_train / 255.0, x_test / 255.0

 
class_names = ['Airplane', 'Car', 'Bird', 'Cat', 'Deer',
               'Dog', 'Frog', 'Horse', 'Ship', 'Truck']

 
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(32, 32, 3)),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),

    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])

 
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

 
model.fit(x_train, y_train, epochs=10, validation_split=0.2)

 
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"\nTest Accuracy: {test_acc:.2f}")

 
import random
i = random.randint(0, len(x_test)-1)
img = x_test[i]
plt.imshow(img)
plt.title(f"Actual: {class_names[int(y_test[i])]}")
plt.axis('off')
plt.show()

prediction = model.predict(img.reshape(1, 32, 32, 3))
predicted_class = class_names[np.argmax(prediction)]
print(f"Predicted: {predicted_class}")