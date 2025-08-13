# capture.py
import os
import datetime
import cv2
import requests

IMAGES_DIR = 'images'
os.makedirs(IMAGES_DIR, exist_ok=True)

def fetch_gopro_image(gopro_ip_or_url: str, dest_path: str) -> bool:
    """Tenta baixar uma foto da GoPro via HTTP. Exemplo de URL: http://192.168.1.10:8080/photo.jpg
    Retorna True se OK."""
    try:
        resp = requests.get(gopro_ip_or_url, timeout=15)
        resp.raise_for_status()
        with open(dest_path, 'wb') as f:
            f.write(resp.content)
        return True
    except Exception as e:
        print('GoPro fetch failed:', e)
        return False

def capture_from_usb(dest_path: str, device_index=0, fallback_width=1280, fallback_height=720) -> bool:
    cap = cv2.VideoCapture(device_index)
    if not cap.isOpened():
        print('USB camera not available')
        return False
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, fallback_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, fallback_height)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        print('Failed to read frame from USB camera')
        return False
    cv2.imwrite(dest_path, frame)
    return True

def capture_daily_image(gopro_url=None, usb_index=0) -> str:
    today = datetime.date.today().isoformat()
    filename = f'{today}.jpg'
    dest = os.path.join(IMAGES_DIR, filename)
    # Se já existe, apenas retorna o caminho
    if os.path.exists(dest):
        return dest
    # Tenta GoPro
    if gopro_url:
        ok = fetch_gopro_image(gopro_url, dest)
        if ok:
            return dest
    # Fallback para USB
    ok = capture_from_usb(dest, device_index=usb_index)
    if ok:
        return dest
    raise RuntimeError('Não foi possível capturar imagem (GoPro e USB falharam)')
