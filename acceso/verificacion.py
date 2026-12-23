"""Verificación completa: identidad y prueba de vida."""
from dataclasses import replace

from acceso.reconocimiento import identificar
from acceso.vida import analizar, es_real


def verificar(frames, config):
    """Identifica el primer frame y comprueba la vida con todos. Cualquier error deniega."""
    resultado = identificar(frames[0], config)
    if not resultado.autorizado or not config.vida:
        return resultado

    def denegar(motivo):
        return replace(resultado, autorizado=False, motivo=motivo, usuario=None)

    if len(frames) < config.vida_frames:
        return denegar("Faltan imágenes para la prueba de vida")
    try:
        real = es_real([analizar(f, config) for f in frames], config.vida_minimo)
    except Exception as e:  # noqa: BLE001
        print(f"Ocurrió un error en la prueba de vida: {e}")
        return denegar("No se pudo hacer la prueba de vida")
    if not real:
        return denegar("No parece una persona real delante de la cámara. Inténtalo con más luz y sin moverte")
    return resultado
