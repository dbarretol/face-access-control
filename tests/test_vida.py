from dataclasses import replace

import numpy as np
import pytest

import medir_vida
from acceso import camara, verificacion
from acceso.configuracion import Configuracion
from acceso.decision import Resultado
from acceso.verificacion import verificar
from acceso.vida import Frame, analizar, es_real

CONFIG = Configuracion('base', 'm', 'retinaface', 'x', {'user001': 'Ana'}, vida_frames=3, vida_minimo=2)
OK = Resultado(True, 'Usuario autorizado', 'Ana', 0.1)
R, F, DOS, NADIE = Frame(1, True, 0.9), Frame(1, False, 0.9), Frame(2), Frame(0)


@pytest.mark.parametrize('frames, pasa', [
    ([R, R, R], True),
    ([R, R, F], True),
    ([R, F, F], False),
    ([F, R, R], False),    # se identificó una foto y luego se puso una persona
    ([R, R, DOS], False),
    ([R, R, NADIE], False),
    ([], False),
])
def test_es_real(frames, pasa):
    assert es_real(frames, 2) is pasa


def test_analizar(deepface):
    cara = {'is_real': True, 'antispoof_score': 0.8}
    deepface.extract_faces.return_value = [cara]
    assert analizar('foto', CONFIG) == Frame(1, True, 0.8)
    assert deepface.extract_faces.call_args.kwargs == {'detector_backend': 'retinaface', 'anti_spoofing': True}
    deepface.extract_faces.return_value = [cara, cara]
    assert analizar('foto', CONFIG) == DOS
    deepface.extract_faces.side_effect = ValueError('Face could not be detected')
    assert analizar('foto', CONFIG) == NADIE


@pytest.fixture
def con(monkeypatch):
    def _con(resultado, analisis):
        vistos = []
        monkeypatch.setattr(verificacion, 'identificar', lambda f, c: vistos.append(f) or resultado)
        monkeypatch.setattr(verificacion, 'analizar', lambda f, c: analisis[f])
        return vistos
    return _con


def test_verificar(con):
    vistos = con(OK, [R, R, R])
    assert verificar([0, 1, 2], CONFIG) == OK and vistos == [0]
    con(OK, [F, R, R])
    r = verificar([0, 1, 2], CONFIG)
    assert not r.autorizado and r.usuario is None and 'persona real' in r.motivo


def test_verificar_sin_identidad_o_desactivada_no_analiza(con):
    no = Resultado(False, 'Usuario no autorizado')
    con(no, [])
    assert verificar([0, 1, 2], CONFIG) == no
    con(OK, [])
    assert verificar([0], replace(CONFIG, vida=False)) == OK


def test_verificar_ante_un_fallo_deniega(con):
    con(OK, [])   # analizar lanza IndexError
    assert not verificar([0, 1, 2], CONFIG).autorizado
    con(OK, [R, R])
    assert not verificar([0, 1], CONFIG).autorizado   # faltan frames


def test_capturar_varios(monkeypatch):
    class Camara:
        def __init__(self, lecturas): self.lecturas = iter(lecturas)
        def read(self): return next(self.lecturas)

    monkeypatch.setattr(camara, 'PAUSA', 0)
    monkeypatch.setattr(camara, 'capturar', lambda cam: 'a')
    assert camara.capturar_varios(Camara([(True, 'b'), (True, 'c')]), 3) == ['a', 'b', 'c']
    with pytest.raises(camara.ErrorCamara):
        camara.capturar_varios(Camara([(True, 'b'), (False, None)]), 3)
    monkeypatch.setattr(camara, 'capturar', lambda cam: None)
    assert camara.capturar_varios(Camara([]), 3) is None


def test_medir_vida_guarda_sin_imagenes(tmp_path, monkeypatch, capsys):
    from acceso import vida
    capturas = iter([[np.zeros(1)] * 3, [np.zeros(1)] * 3, None])
    analisis = iter([R, R, R, F, R, R])
    monkeypatch.setattr(medir_vida, 'RESULTADOS', tmp_path / 'vida.csv')
    monkeypatch.setattr(medir_vida.cv2, 'VideoCapture', lambda i: type('C', (), {'release': lambda s: None})())
    monkeypatch.setattr(medir_vida, 'capturar_varios', lambda cam, n: next(capturas))
    monkeypatch.setattr(vida, 'analizar', lambda img, c: next(analisis))
    assert medir_vida.main(['papel', '--intentos', '3']) == 0
    assert 'ataque con papel: aceptado 1 de 2' in capsys.readouterr().out
    assert [p.name for p in tmp_path.iterdir()] == ['vida.csv']
