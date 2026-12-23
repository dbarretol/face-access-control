from pathlib import Path

import pytest

from acceso.configuracion import ErrorConfiguracion, cargar_configuracion

RAIZ = Path(__file__).parent.parent
RECONOCIMIENTO = '[reconocimiento]\nbase="b"\nmodelo="m"\ndetector="d"\ndistancia="x"\n'


def test_la_configuracion_del_repo_es_valida():
    config = cargar_configuracion(RAIZ / 'config.toml')
    carpetas = {p.name for p in (RAIZ / config.base).iterdir() if p.is_dir()}
    assert set(config.usuarios) <= carpetas


@pytest.mark.parametrize('texto', [
    '',
    'no es toml',
    RECONOCIMIENTO,
    '[usuarios]\nuser001="Ana"\n',
    RECONOCIMIENTO.replace('modelo="m"\n', '') + '[usuarios]\n',
    RECONOCIMIENTO + '[usuarios]\nuser001=""\n',
    RECONOCIMIENTO + '[usuarios]\nuser001=7\n',
    RECONOCIMIENTO + 'umbral=0\n[usuarios]\n',
    RECONOCIMIENTO + 'umbral="0.3"\n[usuarios]\n',
    RECONOCIMIENTO + 'umbral=nan\n[usuarios]\n',
    RECONOCIMIENTO + '[usuarios]\n[registro]\nnitidez_minima=-1\n',
    RECONOCIMIENTO + '[usuarios]\n[vida]\nactiva="no"\n',
    RECONOCIMIENTO + '[usuarios]\n[vida]\nframes=0\n',
    RECONOCIMIENTO + '[usuarios]\n[vida]\nframes=2.5\n',
    RECONOCIMIENTO + '[usuarios]\n[vida]\nframes=2\nminimo_reales=3\n',
    RECONOCIMIENTO + '[usuarios]\n[vida]\nminimo_reales=true\n',
])
def test_rechaza_una_configuracion_invalida(tmp_path, texto):
    ruta = tmp_path / 'config.toml'
    ruta.write_text(texto, encoding='utf-8')
    with pytest.raises(ErrorConfiguracion):
        cargar_configuracion(ruta)


def test_rechaza_un_archivo_que_no_existe(tmp_path):
    with pytest.raises(ErrorConfiguracion):
        cargar_configuracion(tmp_path / 'nada.toml')
