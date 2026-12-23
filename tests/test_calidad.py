import cv2
import numpy as np
import pytest

from acceso.calidad import revisar_foto
from acceso.configuracion import Configuracion

CONFIG = Configuracion('base', 'm', 'retinaface', 'x', {}, tamano_minimo=80, nitidez_minima=40)
NITIDA = np.random.default_rng(0).integers(0, 255, (300, 300, 3), 'uint8')
BORROSA = cv2.GaussianBlur(NITIDA, (0, 0), 8)


def rostro(lado=200, x=20):
    return {'facial_area': {'x': x, 'y': 20, 'w': lado, 'h': lado}}


@pytest.mark.parametrize('foto, rostros, motivo', [
    (NITIDA, [rostro()], None),
    (NITIDA, [rostro(80)], None),
    (NITIDA, [rostro(79)], 'pequeño'),
    (NITIDA, [rostro(100, x=250)], 'pequeño'),   # cortado por el borde
    (NITIDA, [rostro(), rostro(30)], 'una sola persona'),
    (BORROSA, [rostro()], 'borroso'),
])
def test_revisar_foto(deepface, foto, rostros, motivo):
    deepface.extract_faces.return_value = rostros
    resultado = revisar_foto(foto, CONFIG)
    assert resultado is None if motivo is None else motivo in resultado
    # Debe detectar los rostros igual que DeepFace.find, que alinea por defecto
    assert deepface.extract_faces.call_args.kwargs == {'detector_backend': 'retinaface'}


def test_sin_rostro(deepface):
    deepface.extract_faces.side_effect = ValueError('Face could not be detected')
    assert 'ningún rostro' in revisar_foto(NITIDA, CONFIG)
