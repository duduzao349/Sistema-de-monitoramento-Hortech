# detect.py
import numpy as np
import time

try:
    # prefer tflite_runtime no RPi
    from tflite_runtime.interpreter import Interpreter
except Exception:
    # fallback para TensorFlow's interpreter (se disponível)
    try:
        from tensorflow.lite.python.interpreter import Interpreter
    except Exception:
        Interpreter = None

from preprocess import load_and_preprocess_for_model

def load_tflite_model(tflite_path: str):
    if Interpreter is None:
        raise RuntimeError('Nenhum interpretador TFLite disponível. Instale tflite-runtime ou TensorFlow.')
    interpreter = Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return interpreter, input_details, output_details

def predict_pest(image_path: str, tflite_path: str):
    img = load_and_preprocess_for_model(image_path)
    interpreter, input_details, output_details = load_tflite_model(tflite_path)
    input_index = input_details[0]['index']
    input_data = np.expand_dims(img, axis=0).astype(np.float32)
    interpreter.set_tensor(input_index, input_data)
    start = time.time()
    interpreter.invoke()
    infer_time = time.time() - start
    out = interpreter.get_tensor(output_details[0]['index'])
    probs = out[0]
    # se modelo binário com um output sigmoid
    if probs.shape[0] == 1 or probs.size == 1:
        # out pode ser shape (1,1)
        try:
            prob_pest = float(probs.ravel()[-1])
        except Exception:
            prob_pest = float(probs[0])
        # model treinado com sigmoid retorna prob pest diretamente
        prob_healthy = 1.0 - prob_pest
    else:
        # assume [prob_healthy, prob_pest]
        prob_healthy, prob_pest = float(probs[0]), float(probs[1])
    label = 'pest' if prob_pest > 0.5 else 'healthy'
    return {
        'label': label,
        'prob_pest': prob_pest,
        'prob_healthy': prob_healthy,
        'inference_time_s': infer_time
    }
