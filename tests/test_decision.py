import pandas as pd
import pytest

from acceso.decision import decidir

USUARIOS = {'user001': 'Ana', 'user002': 'Luis'}


def rostro(*coincidencias):
    return pd.DataFrame(coincidencias, columns=['identity', 'distance'])


@pytest.mark.parametrize('ruta', ['my_db/user001/1.png', 'my_db\\user001\\1.png'])
def test_autoriza_un_rostro_conocido(ruta):
    r = decidir([rostro((ruta, 5.0))], USUARIOS)
    assert (r.autorizado, r.usuario, r.distancia) == (True, 'Ana', 5.0)


def test_elige_la_menor_distancia():
    r = decidir([rostro(('my_db/user001/1.png', 8.0), ('my_db/user002/1.png', 3.0))], USUARIOS)
    assert r.usuario == 'Luis'


def test_deniega_a_un_desconocido():
    r = decidir([rostro()], USUARIOS)
    assert not r.autorizado and r.usuario is None


@pytest.mark.parametrize('cantidad', [0, 2, 3])
def test_deniega_si_no_hay_exactamente_un_rostro(cantidad):
    r = decidir([rostro(('my_db/user001/1.png', 1.0))] * cantidad, USUARIOS)
    assert not r.autorizado and str(cantidad) in r.motivo


def test_deniega_una_carpeta_sin_nombre():
    # Aunque un usuario autorizado también coincida, manda la más cercana
    r = decidir([rostro(('my_db/user008/1.png', 1.0), ('my_db/user001/1.png', 2.0))], USUARIOS)
    assert not r.autorizado and 'user008' in r.motivo
