import json

import cv2
import numpy as np
import pytest

from acceso import usuarios
from acceso.configuracion import ErrorConfiguracion, cargar_configuracion
from acceso.usuarios import ErrorUsuarios, dar_de_alta, dar_de_baja

FOTO = np.full((10, 10, 3), 127, 'uint8')


@pytest.fixture
def cargar(tmp_path):
    base = tmp_path / 'base'
    (base / 'user001').mkdir(parents=True)
    ruta = tmp_path / 'config.toml'
    ruta.write_text(f"[reconocimiento]\nbase='{base}'\nmodelo='m'\ndetector='d'\ndistancia='x'\n"
                    "[usuarios]\nuser001='Ana'\n", encoding='utf-8')

    def _cargar():
        return base, cargar_configuracion(ruta)
    return _cargar


def test_alta_guarda_fotos_y_autoriza(cargar):
    base, config = cargar()
    assert dar_de_alta(config, '  José   "Pepe" Núñez ', [FOTO, FOTO]) == 'user002'
    assert sorted(p.name for p in (base / 'user002').iterdir()) == ['1.png', '2.png']
    assert (cv2.imread(str(base / 'user002' / '1.png')) == FOTO).all()
    _, config = cargar()
    assert config.usuarios == {'user001': 'Ana', 'user002': 'José "Pepe" Núñez'}
    assert list(config.locales) == ['user002']


def test_alta_no_reutiliza_una_carpeta_existente(cargar):
    base, config = cargar()
    (base / 'user009').mkdir()
    assert dar_de_alta(config, 'Luis', [FOTO]) == 'user010'


@pytest.mark.parametrize('nombre, fotos', [
    ('', [FOTO]), ('  ', [FOTO]), ('a\x00b', [FOTO]), ('ANA', [FOTO]), ('Luis', []),
])
def test_alta_invalida_no_deja_rastro(cargar, nombre, fotos):
    base, config = cargar()
    with pytest.raises(ErrorUsuarios):
        dar_de_alta(config, nombre, fotos)
    assert [p.name for p in base.iterdir()] == ['user001']


def test_alta_interrumpida_no_deja_rastro(cargar, monkeypatch):
    base, config = cargar()
    monkeypatch.setattr(usuarios, '_guardar_locales', lambda *a: (_ for _ in ()).throw(OSError('disco lleno')))
    with pytest.raises(OSError):
        dar_de_alta(config, 'Luis', [FOTO])
    assert [p.name for p in base.iterdir()] == ['user001']


def test_baja_borra_nombre_fotos_y_embeddings(cargar):
    base, config = cargar()
    dar_de_alta(config, 'Luis', [FOTO])
    _, config = cargar()
    cache, rota, antigua = base / 'ds.npz', base / 'rota.npz', base / 'ds.pkl'
    np.savez(cache, identity=['b\\user001\\1.png', 'b\\user002\\1.png', 'b/user002/2.png'],
             embedding=[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    rota.write_bytes(b'nada')
    antigua.write_bytes(b'nada')
    dar_de_baja(config, 'user002')
    assert not (base / 'user002').exists() and not rota.exists() and not antigua.exists()
    with np.load(cache) as datos:
        assert datos['identity'].tolist() == ['b\\user001\\1.png']
        assert datos['embedding'].tolist() == [[1.0, 2.0]]
    assert json.loads((base / 'usuarios.json').read_text(encoding='utf-8')) == {}


def test_baja_fallida_desautoriza_y_se_puede_repetir(cargar, monkeypatch):
    base, config = cargar()
    dar_de_alta(config, 'Luis', [FOTO])
    _, config = cargar()
    with monkeypatch.context() as m:
        m.setattr(usuarios.shutil, 'rmtree', lambda *a, **k: (_ for _ in ()).throw(PermissionError('en uso')))
        with pytest.raises(ErrorUsuarios, match='ya no está autorizado'):
            dar_de_baja(config, 'user002')
    _, config = cargar()
    assert 'user002' not in config.usuarios
    dar_de_baja(config, 'user002')
    assert not (base / 'user002').exists()


@pytest.mark.parametrize('carpeta', ['user001', 'user099', '..', '../user001', 'user002/..', '', '.'])
def test_baja_no_toca_ejemplos_ni_otras_rutas(cargar, carpeta):
    base, config = cargar()
    with pytest.raises(ErrorUsuarios):
        dar_de_baja(config, carpeta)
    assert (base / 'user001').is_dir()


@pytest.mark.parametrize('texto', [
    '{', '[]', '{"../x": "Luis"}', '{"user002": ""}', '{"user002": 3}', '{"user001": "Otro"}',
])
def test_lista_local_invalida_no_carga(cargar, texto):
    base, _ = cargar()
    (base / 'usuarios.json').write_text(texto, encoding='utf-8')
    with pytest.raises(ErrorConfiguracion):
        cargar()
