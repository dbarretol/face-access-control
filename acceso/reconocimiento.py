"""Búsqueda del rostro en la base de usuarios con DeepFace."""
import sys

from deepface import DeepFace

from acceso.decision import Resultado, decidir

# DeepFace imprime emojis. En Windows, si la salida se redirige a un archivo, eso
# lanza un error que acabaría denegando el acceso
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')


def identificar(img, config):
    """Compara una imagen (ruta o array BGR) con la base. Cualquier error deniega."""
    try:
        rostros = DeepFace.find(img_path=img,
                                db_path=config.base,
                                model_name=config.modelo,
                                detector_backend=config.detector,
                                distance_metric=config.distancia,
                                threshold=config.umbral,
                                silent=True,
                                return_type='pandas')
        return decidir(rostros, config.usuarios)
    except Exception as e:  # noqa: BLE001
        print(f"Ocurrió un error al intentar identificar la cara: {e}")
        return Resultado(False, "No se pudo verificar el rostro")
