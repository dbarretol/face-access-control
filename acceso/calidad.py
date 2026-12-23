"""Comprueba que una foto sirve para registrar a un usuario."""
import cv2

from acceso.reconocimiento import DeepFace

LADO = 160


def revisar_foto(img, config):
    """Devuelve el motivo por el que se rechaza la foto (array BGR), o None si sirve."""
    try:
        # Con los mismos ajustes que DeepFace.find: sin alinear, a veces detecta menos rostros
        rostros = DeepFace.extract_faces(img, detector_backend=config.detector)
    except ValueError:
        # DeepFace lanza ValueError cuando no encuentra ningún rostro
        return "no se detectó ningún rostro"
    if len(rostros) != 1:
        return f"debe haber una sola persona y se detectaron {len(rostros)}"

    area = rostros[0]['facial_area']
    x, y = max(area['x'], 0), max(area['y'], 0)
    rostro = img[y:y + area['h'], x:x + area['w']]
    lado = min(rostro.shape[:2])
    if lado < config.tamano_minimo:
        return f"el rostro es muy pequeño ({lado} px; mínimo {config.tamano_minimo})"

    valor = nitidez(rostro)
    if valor < config.nitidez_minima:
        return f"el rostro está borroso (nitidez {valor:.0f}; mínimo {config.nitidez_minima:g})"
    return None


def nitidez(rostro):
    """Varianza del laplaciano, a tamaño fijo para poder comparar fotos distintas."""
    gris = cv2.cvtColor(rostro, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, (LADO, LADO), interpolation=cv2.INTER_AREA)
    return cv2.Laplacian(gris, cv2.CV_64F).var()
