from dataclasses import replace

import pandas as pd
import pytest

from acceso.configuracion import Configuracion
from acceso.identidad import revisar_identidad
from acceso.usuarios import ErrorUsuarios

A, A2, B = [1.0, 0.0], [0.9, 0.3], [0.0, 1.0]
NADIE = pd.DataFrame({'identity': [], 'distance': []})


@pytest.fixture
def config(tmp_path):
    return Configuracion(str(tmp_path), 'm', 'd', 'cosine', {'user001': 'Ana'}, umbral=0.35, umbral_misma_persona=0.5)


@pytest.fixture
def con_fotos(tmp_path):
    (tmp_path / 'user001').mkdir()
    (tmp_path / 'user001' / '1.PNG').write_bytes(b'')


def fotos(deepface, *embeddings):
    deepface.represent.side_effect = [[{'embedding': e}] for e in embeddings]
    return ['foto'] * len(embeddings)


@pytest.mark.parametrize('embeddings, sobran', [
    ([A], None),
    ([A, A2, A], None),
    ([A, B], 'foto 1: 2'),
    ([B, A, A2], 'foto 2: 1'),
    ([A, B, A2, B, A], 'foto 1: 2, 4'),
])
def test_misma_persona(deepface, config, embeddings, sobran):
    motivo = revisar_identidad(fotos(deepface, *embeddings), config)
    assert motivo is None if sobran is None else motivo.endswith(sobran)
    deepface.find.assert_not_called()   # la base está vacía


def test_sin_umbral_propio_usa_el_general(deepface, config):
    config = replace(config, umbral_misma_persona=None, umbral=0.01)
    assert revisar_identidad(fotos(deepface, A, A2), config)
    with pytest.raises(ErrorUsuarios, match='umbral_misma_persona'):
        revisar_identidad(fotos(deepface, A, A2), replace(config, umbral=None))


@pytest.mark.parametrize('carpeta, texto', [('user001', 'Ana'), ('user009', 'sin nombre')])
def test_ya_registrada_en_cualquier_foto(deepface, config, con_fotos, carpeta, texto):
    otra = pd.DataFrame({'identity': [f'base\\{carpeta}\\1.png'], 'distance': [0.1]})
    deepface.find.side_effect = [[NADIE], [otra]]
    motivo = revisar_identidad(fotos(deepface, A, A), config)
    assert f'la foto 2 ya se reconoce como {carpeta} ({texto})' == motivo
    assert deepface.find.call_args.kwargs['threshold'] == 0.35


def test_persona_nueva(deepface, config, con_fotos):
    deepface.find.return_value = [NADIE]
    assert revisar_identidad(fotos(deepface, A, A2), config) is None
    assert deepface.find.call_count == 2


def test_si_no_se_puede_comprobar_no_se_registra(deepface, config, con_fotos):
    deepface.find.side_effect = RuntimeError('fallo')
    with pytest.raises(ErrorUsuarios):
        revisar_identidad(fotos(deepface, A), config)
    deepface.represent.side_effect = [[{'embedding': A}], [{'embedding': A}, {'embedding': B}]]
    with pytest.raises(ErrorUsuarios):
        revisar_identidad(['foto'] * 2, config)
