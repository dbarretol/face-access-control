from dataclasses import replace

import pandas as pd
import pytest

from acceso.configuracion import Configuracion
from acceso.reconocimiento import identificar

CONFIG = Configuracion('base', 'Facenet', 'retinaface', 'euclidean', {'user001': 'Ana'})


@pytest.mark.parametrize('umbral', [None, 0.35])
def test_usa_la_configuracion(deepface, umbral):
    deepface.find.return_value = [pd.DataFrame({'identity': ['base/user001/1.png'], 'distance': [1.0]})]
    assert identificar('foto', replace(CONFIG, umbral=umbral)).usuario == 'Ana'
    deepface.find.assert_called_once_with(
        img_path='foto', db_path='base', model_name='Facenet',
        detector_backend='retinaface', distance_metric='euclidean', threshold=umbral, silent=True,
        return_type='pandas')


def test_un_error_de_deepface_deniega(deepface):
    deepface.find.side_effect = ValueError("Face could not be detected")
    assert not identificar('foto', CONFIG).autorizado


@pytest.mark.parametrize('respuesta', [None, [None], [pd.DataFrame({'otra': [1]})]])
def test_una_respuesta_inesperada_deniega(deepface, respuesta):
    deepface.find.return_value = respuesta
    assert not identificar('foto', CONFIG).autorizado
