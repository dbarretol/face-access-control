import numpy as np
import pytest

from acceso.metricas import Puntuaciones, calibrar, dividir, medir, puntuar


def p(propia, ajena):
    return Puntuaciones(np.array(propia, float), np.array(ajena, float), np.arange(len(propia)))


def test_puntuar_usa_la_foto_mas_cercana_y_no_la_propia_foto():
    r = puntuar([[0], [1], [5], [10], [12]], ['a', 'a', 'a', 'b', 'b'], 'euclidean')
    assert r.propia.tolist() == [1, 1, 4, 2, 2]
    assert r.ajena.tolist() == [10, 9, 5, 5, 7]


@pytest.mark.parametrize('distancia, esperada', [('cosine', 1), ('euclidean', 5), ('euclidean_l2', 2 ** .5)])
def test_formulas_de_distancia(distancia, esperada):
    # Perpendiculares, de longitud 3 y 4
    r = puntuar([[3, 0], [3, 0], [0, 4], [0, 4]], list('aabb'), distancia)
    assert r.ajena == pytest.approx([esperada] * 4) and r.propia == pytest.approx([0] * 4)


@pytest.mark.parametrize('personas', [['a', 'a', 'a'], ['a', 'a', 'b']])
def test_puntuar_exige_datos_suficientes(personas):
    with pytest.raises(ValueError):
        puntuar([[0], [1], [2]], personas, 'euclidean')


def test_medir():
    #          entra  rechazado  confundido  entra, pero de intruso también
    t = medir(p([1, 9, 4, 1], [9, 9, 2, 3]), 5)
    assert (t.fotos, t.rechazados, t.confundidos, t.aceptados) == (4, 2, 1, 2)


@pytest.mark.parametrize('objetivo, aceptados', [(0, 0), (.09, 0), (.1, 1), (.35, 3)])
def test_calibrar_no_supera_el_objetivo(objetivo, aceptados):
    datos = p([0] * 10, range(1, 11))
    assert medir(datos, calibrar(datos, objetivo)).aceptados == aceptados


def test_calibrar_con_empates_no_supera_el_objetivo():
    datos = p([0] * 10, [1] * 5 + [2] * 5)
    assert medir(datos, calibrar(datos, .2)).aceptados == 0


def test_dividir_no_comparte_personas():
    personas = np.repeat(np.arange(10), 3)
    (a, pa), (b, pb) = dividir(personas[:, None], personas)
    assert not set(pa) & set(pb) and len(set(pa)) == len(set(pb)) == 5
    assert (a[:, 0] == pa).all() and (b[:, 0] == pb).all()
