"""Prueba de vida: distingue a una persona de una foto o una pantalla."""
from dataclasses import dataclass

from acceso.reconocimiento import DeepFace


@dataclass(frozen=True)
class Frame:
    rostros: int
    real: bool = False
    seguridad: float = 0.0   # del modelo en su veredicto, de 0 a 1


def analizar(img, config):
    """Pasa el modelo anti-spoofing a un frame (array BGR)."""
    try:
        rostros = DeepFace.extract_faces(img, detector_backend=config.detector, anti_spoofing=True)
    except ValueError:
        # DeepFace lanza ValueError cuando no encuentra ningún rostro
        return Frame(0)
    if len(rostros) != 1:
        return Frame(len(rostros))
    return Frame(1, rostros[0]['is_real'] is True, float(rostros[0]['antispoof_score']))


def es_real(frames, minimo):
    """Decide con los frames ya analizados. El primero es el que se identificó.

    El primero siempre debe ser real: si no, bastaría con enseñar la foto de otro
    y ponerse delante en los siguientes.
    """
    if not frames or any(f.rostros != 1 for f in frames):
        return False
    return frames[0].real and sum(f.real for f in frames) >= minimo
