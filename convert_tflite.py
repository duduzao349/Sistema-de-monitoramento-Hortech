# convert_tflite.py (rodar em PC/Colab)
import tensorflow as tf

saved_model_dir = 'models/mobilenet_v2_saved_model'
converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
# Post-training quantization (float16 ou dynamic)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_model = converter.convert()
open('models/model.tflite', 'wb').write(tflite_model)
print('TFLite model saved to models/model.tflite')
