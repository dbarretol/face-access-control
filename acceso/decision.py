"""Decide si se autoriza el acceso. No depende de DeepFace ni de la cámara."""
from dataclasses import dataclass
from pathlib import PureWindowsPath


@dataclass(frozen=True)
class Resultado:
    autorizado: bool
    motivo: str
    usuario: str | None = None
    distancia: float | None = None


def decidir(rostros, usuarios):
    """Aplica las reglas de acceso.

    rostros: un dataframe de coincidencias por cada rostro detectado, como los
    devuelve DeepFace.find. usuarios: nombre de cada carpeta autorizada.
    """
    if len(rostros) != 1:
        return Resultado(False, f"Debe haber un solo rostro y se detectaron {len(rostros)}")

    coincidencias = rostros[0]
    if coincidencias.empty:
        return Resultado(False, "Usuario no autorizado")

    # Registro con menor distancia. Su carpeta identifica al usuario.
    # PureWindowsPath entiende tanto '\' como '/'
    mejor = coincidencias.loc[coincidencias['distance'].idxmin()]
    carpeta = PureWindowsPath(mejor['identity']).parent.name
    distancia = float(mejor['distance'])

    if carpeta not in usuarios:
        return Resultado(False, f"La carpeta '{carpeta}' no está en la lista de usuarios", distancia=distancia)

    return Resultado(True, "Usuario autorizado", usuarios[carpeta], distancia)
