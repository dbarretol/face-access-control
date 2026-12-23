"""Comandos de usuarios.py, con la revisión de fotos y la cámara simuladas."""
import cv2
import numpy as np
import pytest

import usuarios
from acceso import calidad, identidad

FOTO = np.full((10, 10, 3), 127, 'uint8')


@pytest.fixture
def base(tmp_path, monkeypatch):
    base = tmp_path / 'base'
    (base / 'user001').mkdir(parents=True)
    ruta = tmp_path / 'config.toml'
    ruta.write_text(f"[reconocimiento]\nbase='{base}'\nmodelo='m'\ndetector='d'\ndistancia='x'\n"
                    "[usuarios]\nuser001='Ana'\n", encoding='utf-8')
    monkeypatch.setattr(usuarios, 'CONFIG', ruta)
    monkeypatch.setattr(calidad, 'revisar_foto', lambda foto, config: None)
    monkeypatch.setattr(identidad, 'revisar_identidad', lambda fotos, config: None)
    return base


@pytest.fixture
def foto(tmp_path):
    ruta = tmp_path / 'cámara ñ.png'
    ruta.write_bytes(cv2.imencode('.png', FOTO)[1].tobytes())
    return str(ruta)


def test_registrar_listar_y_baja(base, foto, capsys, monkeypatch):
    assert usuarios.main(['registrar', 'Luis', foto]) == 0
    usuarios.main(['listar'])
    assert 'user002  Luis  (local)' in capsys.readouterr().out
    monkeypatch.setattr('builtins.input', lambda t: 'n')
    assert usuarios.main(['baja', 'user002']) == 0
    assert (base / 'user002').exists()
    monkeypatch.setattr('builtins.input', lambda t: 's')
    assert usuarios.main(['baja', 'user002']) == 0
    assert not (base / 'user002').exists()


def test_una_foto_rechazada_no_registra_a_nadie(base, foto, capsys, monkeypatch):
    motivos = iter([None, 'debe haber una sola persona y se detectaron 2'])
    monkeypatch.setattr(calidad, 'revisar_foto', lambda f, c: next(motivos))
    assert usuarios.main(['registrar', 'Luis', foto, foto]) == 1
    assert 'una sola persona' in capsys.readouterr().out
    assert [p.name for p in base.iterdir()] == ['user001']


def test_identidad_rechazada_no_registra_a_nadie(base, foto, capsys, monkeypatch):
    monkeypatch.setattr(identidad, 'revisar_identidad', lambda f, c: 'la foto 1 ya se reconoce como user001 (Ana)')
    assert usuarios.main(['registrar', 'Luis', foto]) == 1
    assert 'ya se reconoce como user001' in capsys.readouterr().out
    assert [p.name for p in base.iterdir()] == ['user001']


def test_archivo_que_no_es_imagen(base, tmp_path):
    for nombre, datos in (('x.png', b'hola'), ('vacio.png', b'')):
        (tmp_path / nombre).write_bytes(datos)
        assert usuarios.main(['registrar', 'Luis', str(tmp_path / nombre)]) == 1
    assert usuarios.main(['registrar', 'Luis', 'no_existe.png']) == 1


@pytest.mark.parametrize('args', [['Luis'], ['Luis', 'a.png', '--camara', '2'], ['Luis', '--camara', '0']])
def test_argumentos_invalidos(base, args):
    with pytest.raises(SystemExit):
        usuarios.main(['registrar', *args])


@pytest.mark.parametrize('frames, registrados', [([FOTO, FOTO, FOTO], 2), ([FOTO, None], 0)])
def test_camara_repite_las_rechazadas_y_permite_cancelar(base, monkeypatch, frames, registrados):
    class Camara:
        liberada = False

        def release(self):
            self.liberada = True

    cam, frames, motivos = Camara(), iter(frames), iter(['borroso', None, None])
    monkeypatch.setattr(usuarios.cv2, 'VideoCapture', lambda i: cam)
    monkeypatch.setattr(usuarios, 'capturar', lambda c: next(frames))
    monkeypatch.setattr(calidad, 'revisar_foto', lambda f, c: next(motivos))
    assert usuarios.main(['registrar', 'Luis', '--camara', '2']) == 0
    assert cam.liberada
    assert len(list(base.glob('user002/*.png'))) == registrados
