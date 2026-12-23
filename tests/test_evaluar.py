import json

import pytest

import evaluar


class SinProcesos:
    """Ejecuta las tareas en este proceso, para que use el DeepFace simulado."""
    def __init__(self, procesos): pass
    def __enter__(self): return self
    def __exit__(self, *a): pass

    def submit(self, f, *args):
        from concurrent.futures import Future
        tarea = Future()
        tarea.set_result(f(*args))
        return tarea


@pytest.fixture
def carpeta(tmp_path, monkeypatch, deepface):
    monkeypatch.setattr(evaluar, 'ProcessPoolExecutor', SinProcesos)
    deepface.extract_faces.return_value = [{'face': 'cara'}]
    deepface.represent.return_value = [{'embedding': [1.0, 0.0]}]
    for persona in ('user001', 'user002'):
        (tmp_path / persona).mkdir()
        for i in (1, 2):
            (tmp_path / persona / f'{i}.png').write_bytes(b'foto')
    (tmp_path / 'user001' / 'nota.txt').write_text('no es una foto')
    return tmp_path


def registros(carpeta, modelos=('Facenet',), detector='retinaface'):
    return evaluar.obtener_registros(carpeta, detector, list(modelos), 1)


def test_reutiliza_la_cache(carpeta, deepface):
    assert len(registros(carpeta)) == 4
    deepface.extract_faces.reset_mock()
    assert len(registros(carpeta)) == 4
    deepface.extract_faces.assert_not_called()


def test_recalcula_solo_lo_que_cambia(carpeta, deepface):
    registros(carpeta)
    (carpeta / 'user001' / '1.png').write_bytes(b'otra foto')
    (carpeta / 'user002' / '2.png').unlink()
    deepface.extract_faces.reset_mock()
    assert len(registros(carpeta)) == 3
    assert deepface.extract_faces.call_count == 1
    assert len(json.loads((carpeta / 'evaluacion.json').read_bytes())) == 3
    registros(carpeta, ['Facenet', 'ArcFace'])
    assert deepface.extract_faces.call_count == 4
    registros(carpeta, detector='opencv')
    assert deepface.extract_faces.call_count == 7


def test_no_mezcla_versiones_de_deepface(carpeta, deepface, monkeypatch):
    registros(carpeta)
    deepface.extract_faces.reset_mock()
    monkeypatch.setattr(evaluar, 'VERSION', 'otra')
    registros(carpeta)
    assert deepface.extract_faces.call_count == 4


def test_la_baja_borra_tambien_estos_embeddings(carpeta):
    from acceso.usuarios import _borrar_embeddings
    registros(carpeta)
    _borrar_embeddings(carpeta, 'user001')
    quedan = json.loads((carpeta / 'evaluacion.json').read_bytes())
    assert len(quedan) == 2 and all('user002' in r['identity'] for r in quedan)


def test_filtrar_descarta_fotos_y_personas_sin_datos():
    def r(ruta, rostros=1): return {'identity': ruta, 'rostros': rostros}
    datos = [r('b/ana/1.png'), r('b/ana/2.png'), r('b/luis/1.png'), r('b/luis/2.png', 2), r('b/luis/3.png', 0)]
    utiles, personas = evaluar.filtrar(datos)
    assert personas == ['ana', 'ana'] and utiles == datos[:2]


@pytest.mark.parametrize('cuantas, calibra', [(19, False), (20, True)])
def test_solo_calibra_con_suficientes_personas(capsys, cuantas, calibra):
    datos = [{'embeddings': {'M': [i * 100 + j]}} for i in range(cuantas) for j in range(2)]
    personas = [i for i in range(cuantas) for _ in range(2)]
    evaluar.mostrar(datos, personas, ['M'], ['euclidean'], 0.01, lambda m, d: 10)
    salida = capsys.readouterr().out
    assert ('no se calibra' in salida) != calibra
    assert f'0/{cuantas * 2} (0.0 %)' in salida
