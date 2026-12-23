"""Alta y baja de usuarios locales. No depende de DeepFace ni de la cámara.

Los nombres se guardan en <base>/usuarios.json, que git ignora. Los usuarios de
config.toml son los ejemplos del repo y no se modifican desde aquí.
"""
import json
import os
import pickle
import re
import shutil
from pathlib import Path

import cv2

ARCHIVO = 'usuarios.json'
CARPETA = re.compile(r'user(\d{3,})')


class ErrorUsuarios(Exception):
    """No se pudo completar la operación."""


def leer_locales(base):
    """Devuelve {carpeta: nombre}, o {} si aún no hay usuarios locales."""
    ruta = Path(base) / ARCHIVO
    try:
        datos = json.loads(ruta.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        raise ErrorUsuarios(f"No se pudo leer {ruta}: {e}") from e

    if not isinstance(datos, dict) or not all(
            CARPETA.fullmatch(c) and isinstance(n, str) and n.strip() for c, n in datos.items()):
        raise ErrorUsuarios(f"{ruta} no tiene el formato esperado")
    return datos


def dar_de_alta(config, nombre, fotos):
    """Crea un usuario con sus fotos (arrays BGR ya revisados) y devuelve su carpeta."""
    nombre = ' '.join(nombre.split())
    if not nombre or not nombre.isprintable():
        raise ErrorUsuarios("El nombre no es válido")
    if nombre.casefold() in {n.casefold() for n in config.usuarios.values()}:
        raise ErrorUsuarios(f"Ya existe un usuario llamado {nombre}")
    if not fotos:
        raise ErrorUsuarios("Hace falta al menos una foto")

    base = Path(config.base)
    if not base.is_dir():
        raise ErrorUsuarios(f"No existe la carpeta {base}")
    carpeta = _siguiente_carpeta(base, config.usuarios)
    destino = base / carpeta
    destino.mkdir()
    try:
        for i, foto in enumerate(fotos, start=1):
            # Se vuelve a codificar: así no se conservan metadatos como la ubicación
            ok, datos = cv2.imencode('.png', foto)
            if not ok:
                raise ErrorUsuarios(f"No se pudo guardar la foto {i}")
            (destino / f'{i}.png').write_bytes(datos.tobytes())
        # El nombre va al final: sin él, la carpeta no se autoriza
        _guardar_locales(base, {**leer_locales(base), carpeta: nombre})
    except BaseException:
        shutil.rmtree(destino, ignore_errors=True)
        raise
    return carpeta


def dar_de_baja(config, carpeta):
    """Borra el nombre, los embeddings y las fotos de un usuario local."""
    comprobar_baja(config, carpeta)
    base = Path(config.base)

    # Primero el nombre: si algo falla después, ya no está autorizado
    locales = leer_locales(base)
    if locales.pop(carpeta, None) is not None:
        _guardar_locales(base, locales)
    try:
        _borrar_embeddings(base, carpeta)
        if (base / carpeta).exists():
            shutil.rmtree(base / carpeta)
    except OSError as e:
        raise ErrorUsuarios(
            f"{carpeta} ya no está autorizado, pero quedan datos suyos: {e}. Repite la baja") from e


def comprobar_baja(config, carpeta):
    if not CARPETA.fullmatch(carpeta):
        raise ErrorUsuarios(f"'{carpeta}' no es una carpeta de usuario, por ejemplo user008")
    if carpeta in config.usuarios and carpeta not in config.locales:
        raise ErrorUsuarios(f"{carpeta} está en config.toml: quítalo de ahí y borra su carpeta a mano")
    if carpeta not in config.locales and not (Path(config.base) / carpeta).is_dir():
        raise ErrorUsuarios(f"No existe {carpeta}")


def _siguiente_carpeta(base, usuarios):
    nombres = [p.name for p in base.iterdir()] + list(usuarios)
    numeros = [int(m.group(1)) for m in map(CARPETA.fullmatch, nombres) if m]
    return f'user{max(numeros, default=0) + 1:03d}'


def _guardar_locales(base, locales):
    texto = json.dumps(locales, ensure_ascii=False, indent=2)
    _reemplazar(Path(base) / ARCHIVO, texto.encode('utf-8'))


def _borrar_embeddings(base, carpeta):
    """Quita al usuario de las cachés de DeepFace, sin recalcular las demás."""
    for cache in base.glob('*.pkl'):
        try:
            registros = pickle.loads(cache.read_bytes())
            quedan = [r for r in registros if re.split(r'[\\/]', r['identity'])[-2] != carpeta]
        except OSError:
            raise
        except Exception:
            # Caché ilegible: se borra entera y DeepFace la vuelve a crear
            cache.unlink()
            continue
        if len(quedan) != len(registros):
            _reemplazar(cache, pickle.dumps(quedan))


def _reemplazar(ruta, datos):
    """Escribe sin dejar nunca el archivo a medias."""
    temporal = ruta.with_name(ruta.name + '.tmp')
    temporal.write_bytes(datos)
    os.replace(temporal, ruta)
