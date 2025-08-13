# train.py (rodar em PC/Colab com GPU)
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# Dados: organize em pasta `dataset/train/healthy`, `dataset/train/pest`, `dataset/val/healthy`, `dataset/val/pest`
IMG_SIZE = (224,224)
BATCH = 32
EPOCHS = 10

train_datagen = ImageDataGenerator(rescale=1./255,
                                   rotation_range=20,
                                   width_shift_range=0.1,
                                   height_shift_range=0.1,
                                   horizontal_flip=True)
val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory('dataset/train', target_size=IMG_SIZE, batch_size=BATCH, class_mode='binary')
val_gen = val_datagen.flow_from_directory('dataset/val', target_size=IMG_SIZE, batch_size=BATCH, class_mode='binary')

base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(*IMG_SIZE,3))
base_model.trainable = False

x = base_model.output
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation='sigmoid')(x)  # binário
model = models.Model(inputs=base_model.input, outputs=outputs)

model.compile(optimizer=tf.keras.optimizers.Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])

model.fit(train_gen, validation_data=val_gen, epochs=EPOCHS)

# fine-tune opcional
base_model.trainable = True
for layer in base_model.layers[:-50]:
    layer.trainable = False
model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss='binary_crossentropy', metrics=['accuracy'])
model.fit(train_gen, validation_data=val_gen, epochs=5)

# Salva o modelo Keras
model.save('models/mobilenet_v2_saved_model')
