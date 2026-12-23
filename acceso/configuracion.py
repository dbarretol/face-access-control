"""Lectura de config.toml y de los usuarios locales."""
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from acceso.usuarios import ErrorUsuarios, leer_locales


class ErrorConfiguracion(Exception):
    """El archivo de configuración falta o no es válido."""


@dataclass(frozen=True)
class Configuracion:
    base: str
    modelo: str
    detector: str
    distancia: str
    usuarios: dict[str, str]   # todos los autorizados: config.toml y locales
    tamano_minimo: int = 80
    nitidez_minima: float = 40
    umbral: float | None = None   # None: el que trae DeepFace
    umbral_misma_persona: float | None = None   # None: el mismo que umbral
    vida: bool = True
    vida_frames: int = 3
    vida_minimo: int = 2   # frames reales necesarios; el primero siempre debe serlo
    locales: dict[str, str] = field(default_factory=dict)


def cargar_configuracion(ruta):
    try:
        datos = tomllib.loads(Path(ruta).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise ErrorConfiguracion(f"No se pudo leer {ruta}: {e}") from e

    reconocimiento = datos.get('reconocimiento')
    usuarios = datos.get('usuarios')
    if not isinstance(reconocimiento, dict) or not isinstance(usuarios, dict):
        raise ErrorConfiguracion(f"{ruta} debe tener las secciones [reconocimiento] y [usuarios]")

    valores = {}
    for clave in ('base', 'modelo', 'detector', 'distancia'):
        valores[clave] = _texto(reconocimiento, clave, f"{ruta} [reconocimiento]")
    nombres = {carpeta: _texto(usuarios, carpeta, f"{ruta} [usuarios]") for carpeta in usuarios}

    umbral = reconocimiento.get('umbral')
    if umbral is not None:
        _positivo(umbral, 'umbral', f"{ruta} [reconocimiento]")

    registro = datos.get('registro', {})
    if not isinstance(registro, dict):
        raise ErrorConfiguracion(f"{ruta}: [registro] debe ser una sección")
    minimos = {}
    for clave in ('tamano_minimo', 'nitidez_minima', 'umbral_misma_persona'):
        if clave in registro:
            minimos[clave] = _positivo(registro[clave], clave, f"{ruta} [registro]")

    vida = _vida(datos.get('vida', {}), f"{ruta} [vida]")

    try:
        locales = leer_locales(valores['base'])
    except ErrorUsuarios as e:
        raise ErrorConfiguracion(str(e)) from e
    repetidas = sorted(nombres.keys() & locales.keys())
    if repetidas:
        raise ErrorConfiguracion(f"Usuarios repetidos en {ruta} y en la lista local: {', '.join(repetidas)}")

    return Configuracion(**valores, usuarios={**nombres, **locales}, locales=locales,
                         umbral=umbral, **minimos, **vida)


def _vida(seccion, donde):
    if not isinstance(seccion, dict):
        raise ErrorConfiguracion(f"{donde} debe ser una sección")
    activa = seccion.get('activa', Configuracion.vida)
    frames = seccion.get('frames', Configuracion.vida_frames)
    minimo = seccion.get('minimo_reales', Configuracion.vida_minimo)
    if not isinstance(activa, bool):
        raise ErrorConfiguracion(f"{donde}: 'activa' debe ser true o false")
    if type(frames) is not int or type(minimo) is not int or not 1 <= minimo <= frames <= 10:
        raise ErrorConfiguracion(f"{donde}: 'frames' va de 1 a 10 y 'minimo_reales' de 1 a 'frames'")
    return {'vida': activa, 'vida_frames': frames, 'vida_minimo': minimo}


def _positivo(valor, clave, donde):
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not valor > 0:
        raise ErrorConfiguracion(f"{donde}: '{clave}' debe ser un número mayor que cero")
    return valor


def _texto(seccion, clave, donde):
    valor = seccion.get(clave)
    if not isinstance(valor, str) or not valor.strip():
        raise ErrorConfiguracion(f"{donde}: '{clave}' debe ser un texto no vacío")
    return valor
