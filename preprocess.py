# preprocess.py
import cv2
import numpy as np

TARGET_SIZE = (224, 224)

def load_and_preprocess_for_model(image_path: str):
    """Carrega imagem, redimensiona e normaliza para MobileNetV2 preprocess_input (-1..1)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'Imagem não encontrada: {image_path}')
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, TARGET_SIZE)
    # MobileNetV2 espera pixels entre -1 e 1
    img_norm = (img_resized.astype('float32') / 127.5) - 1.0
    return img_norm

def segment_plant_by_green(image_path: str, blur_ksize=5):
    """Segmentação simples por cor verde em HSV. Retorna máscara binária e área (nº pixels)."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f'Imagem não encontrada: {image_path}')
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # faixa de verde (ajustar conforme planta/iluminação)
    lower = np.array([25, 40, 30])  # H,S,V
    upper = np.array([100, 255, 255])
    mask = cv2.inRange(img_hsv, lower, upper)
    mask = cv2.medianBlur(mask, blur_ksize)
    # remover ruído pequeno
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    area = int(cv2.countNonZero(mask))
    # bounding box area
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bbox_area = 0
    if contours:
        c = max(contours, key=cv2.contourArea)
        x,y,w,h = cv2.boundingRect(c)
        bbox_area = w*h
    return mask, area, bbox_area
