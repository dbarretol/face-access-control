"""Comprueba que las fotos de un registro son de una sola persona, y que es nueva."""
from pathlib import Path, PureWindowsPath

import numpy as np

from acceso.metricas import distancias
from acceso.reconocimiento import DeepFace
from acceso.usuarios import ErrorUsuarios

EXTENSIONES = {'.png', '.jpg', '.jpeg'}


def revisar_identidad(fotos, config):
    """Devuelve el motivo por el que se rechaza el registro, o None si es válido.

    Las fotos (arrays BGR) ya pasaron revisar_foto. Si no se puede comprobar,
    lanza ErrorUsuarios: ante la duda, no se registra.
    """
    try:
        return _otra_persona(fotos, config) or _ya_registrada(fotos, config)
    except ErrorUsuarios:
        raise
    except Exception as e:
        raise ErrorUsuarios(f"No se pudo comprobar la identidad: {e}") from e


def _otra_persona(fotos, config):
    if len(fotos) < 2:
        return None
    limite = config.umbral_misma_persona or config.umbral
    if limite is None:
        raise ErrorUsuarios("Falta 'umbral_misma_persona' en la sección [registro]")

    embeddings = []
    for foto in fotos:
        rostros = DeepFace.represent(foto, model_name=config.modelo, detector_backend=config.detector)
        if len(rostros) != 1:
            raise ErrorUsuarios(f"Se detectaron {len(rostros)} rostros en una de las fotos")
        embeddings.append(rostros[0]['embedding'])

    parecidas = distancias(np.array(embeddings, dtype=float), config.distancia) <= limite
    np.fill_diagonal(parecidas, True)
    # La referencia es la foto que más se parece al resto: así se señala la que sobra
    referencia = int(parecidas.sum(axis=1).argmax())
    distintas = [str(i + 1) for i in np.flatnonzero(~parecidas[referencia])]
    if distintas:
        return (f"no todas las fotos parecen de la misma persona. "
                f"No se parecen a la foto {referencia + 1}: {', '.join(distintas)}")
    return None


def _ya_registrada(fotos, config):
    """Busca igual que al pedir acceso: ninguna foto debe abrir ya como otro usuario."""
    if not any(p.suffix.lower() in EXTENSIONES for p in Path(config.base).rglob('*')):
        return None   # DeepFace falla si la base está vacía

    for i, foto in enumerate(fotos, start=1):
        for coincidencias in DeepFace.find(img_path=foto,
                                           db_path=config.base,
                                           model_name=config.modelo,
                                           detector_backend=config.detector,
                                           distance_metric=config.distancia,
                                           threshold=config.umbral,
                                           silent=True,
                                           return_type='pandas'):
            if not coincidencias.empty:
                mejor = coincidencias.loc[coincidencias['distance'].idxmin()]
                carpeta = PureWindowsPath(mejor['identity']).parent.name
                nombre = config.usuarios.get(carpeta, 'sin nombre')
                return f"la foto {i} ya se reconoce como {carpeta} ({nombre})"
    return None
