"""Mide falsos rechazos y falsos aceptados. No depende de DeepFace.

Imita al programa: cada foto se compara con todas las demás y manda la más cercana.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Puntuaciones:
    """Una fila por foto."""
    propia: np.ndarray    # distancia a la foto más cercana de la misma persona
    ajena: np.ndarray     # distancia a la foto más cercana de otra persona
    personas: np.ndarray


@dataclass(frozen=True)
class Tasas:
    fotos: int
    rechazados: int       # personas registradas que no entran con su nombre
    confundidos: int      # de los anteriores, los que entrarían con el nombre de otro
    aceptados: int        # intrusos que entran


def puntuar(embeddings, personas, distancia):
    """Cada persona necesita al menos dos fotos, y hacen falta dos personas."""
    personas = np.asarray(personas)
    matriz = distancias(np.asarray(embeddings, dtype=float), distancia)
    np.fill_diagonal(matriz, np.inf)
    misma = personas[:, None] == personas[None, :]
    propia = np.where(misma, matriz, np.inf).min(axis=1)
    ajena = np.where(misma, np.inf, matriz).min(axis=1)
    if not (np.isfinite(propia).all() and np.isfinite(ajena).all()):
        raise ValueError("Hacen falta dos personas o más, con al menos dos fotos cada una")
    return Puntuaciones(propia, ajena, personas)


def medir(p, umbral):
    entra = (p.propia <= umbral) & (p.propia < p.ajena)
    confundido = (p.ajena <= umbral) & (p.ajena <= p.propia)
    # Como intruso, su persona no está registrada: solo cuentan las fotos ajenas
    return Tasas(len(p.propia), int((~entra).sum()), int(confundido.sum()), int((p.ajena <= umbral).sum()))


def calibrar(p, objetivo):
    """Mayor umbral cuya tasa de intrusos aceptados no pasa del objetivo (0 a 1)."""
    ajenas = np.sort(p.ajena)
    permitidos = int(np.floor(objetivo * len(ajenas)))
    if permitidos >= len(ajenas):
        return float(ajenas[-1])
    return float(np.nextafter(ajenas[permitidos], -np.inf))


def dividir(p_embeddings, personas, semilla=0):
    """Separa a las personas en dos mitades: una para calibrar y otra para probar."""
    personas = np.asarray(personas)
    unicas = np.unique(personas)
    np.random.default_rng(semilla).shuffle(unicas)
    en_ajuste = np.isin(personas, unicas[:len(unicas) // 2])
    datos = np.asarray(p_embeddings, dtype=float)
    return (datos[en_ajuste], personas[en_ajuste]), (datos[~en_ajuste], personas[~en_ajuste])


def distancias(e, distancia):
    """Matriz de distancias entre todos los embeddings (uno por fila)."""
    if distancia in ('cosine', 'euclidean_l2'):
        e = e / np.linalg.norm(e, axis=1, keepdims=True)
    elif distancia != 'euclidean':
        raise ValueError(f"Distancia desconocida: {distancia}")
    producto = e @ e.T
    if distancia == 'cosine':
        return 1 - producto
    cuadrados = np.diag(producto)
    return np.sqrt(np.maximum(cuadrados[:, None] + cuadrados[None, :] - 2 * producto, 0))
