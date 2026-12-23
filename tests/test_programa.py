"""Programa completo con una cámara simulada."""
import numpy as np
import pytest

import authorize
from acceso import camara
from acceso.configuracion import ErrorConfiguracion
from acceso.decision import Resultado


class Camara:
    def __init__(self, funciona=True):
        self.funciona = funciona
        self.liberada = False

    def read(self):
        return self.funciona, np.zeros((4, 4, 3), 'uint8')

    def release(self):
        self.liberada = True


@pytest.fixture
def ejecutar(monkeypatch, capsys):
    def _ejecutar(teclas=(), respuestas=('n',), resultado=None, funciona=True, visible=1):
        cam, llamadas, cierres = Camara(funciona), [], []
        teclas, respuestas = iter(teclas), iter(respuestas)
        monkeypatch.setattr(authorize.cv2, 'VideoCapture', lambda i: cam)
        monkeypatch.setattr(camara.cv2, 'namedWindow', lambda *a: None)
        monkeypatch.setattr(camara.cv2, 'imshow', lambda *a: None)
        monkeypatch.setattr(camara.cv2, 'destroyAllWindows', lambda: cierres.append(1))
        monkeypatch.setattr(camara.cv2, 'waitKey', lambda ms: next(teclas))
        monkeypatch.setattr(camara.cv2, 'getWindowProperty', lambda *a: visible)
        monkeypatch.setattr(authorize, 'identificar', lambda f, c: llamadas.append(f) or resultado)
        monkeypatch.setattr('builtins.input', lambda texto: next(respuestas))
        codigo = authorize.main()
        assert cam.liberada and cierres
        return codigo, len(llamadas), capsys.readouterr().out
    return _ejecutar


S = ord('s')
OK = Resultado(True, 'Usuario autorizado', 'Ana', 1.0)
NO = Resultado(False, 'Usuario no autorizado')


def test_da_la_bienvenida(ejecutar):
    codigo, llamadas, salida = ejecutar([255, S], resultado=OK)
    assert (codigo, llamadas) == (0, 1) and 'Bienvenido Ana' in salida


def test_deniega(ejecutar):
    _, _, salida = ejecutar([S], resultado=NO)
    assert 'Acceso denegado' in salida and 'Bienvenido' not in salida


def test_se_puede_repetir(ejecutar):
    assert ejecutar([S, S], respuestas=('S', 'n'), resultado=OK)[1] == 2


@pytest.mark.parametrize('teclas, visible', [([ord('q')], 1), ([27], 1), ([255], 0)])
def test_cancelar_no_identifica(ejecutar, teclas, visible):
    codigo, llamadas, _ = ejecutar(teclas, visible=visible)
    assert (codigo, llamadas) == (0, 0)


def test_sin_camara(ejecutar):
    codigo, llamadas, salida = ejecutar(funciona=False)
    assert (codigo, llamadas) == (1, 0) and 'No se pudo leer la cámara' in salida


def test_configuracion_invalida_no_abre_la_camara(monkeypatch):
    def falla(ruta):
        raise ErrorConfiguracion('mal')
    monkeypatch.setattr(authorize, 'cargar_configuracion', falla)
    monkeypatch.setattr(authorize.cv2, 'VideoCapture', lambda i: pytest.fail('abrió la cámara'))
    assert authorize.main() == 1
