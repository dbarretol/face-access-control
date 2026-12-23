"""Lectura de config.toml."""
import tomllib
from dataclasses import dataclass
from pathlib import Path


class ErrorConfiguracion(Exception):
    """El archivo de configuración falta o no es válido."""


@dataclass(frozen=True)
class Configuracion:
    base: str
    modelo: str
    detector: str
    distancia: str
    usuarios: dict[str, str]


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

    return Configuracion(**valores, usuarios=nombres)


def _texto(seccion, clave, donde):
    valor = seccion.get(clave)
    if not isinstance(valor, str) or not valor.strip():
        raise ErrorConfiguracion(f"{donde}: '{clave}' debe ser un texto no vacío")
    return valor
