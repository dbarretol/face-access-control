"""Búsqueda del rostro en la base de usuarios con DeepFace."""
import logging
import os

# Oculta los avisos informativos de TensorFlow, no los errores.
# Tiene que ir antes de importar deepface
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

from deepface import DeepFace

from acceso.decision import Resultado, decidir


def identificar(img, config):
    """Compara una imagen (ruta o array BGR) con la base. Cualquier error deniega."""
    try:
        rostros = DeepFace.find(img_path=img,
                                db_path=config.base,
                                model_name=config.modelo,
                                detector_backend=config.detector,
                                distance_metric=config.distancia,
                                threshold=config.umbral,
                                silent=True)
        return decidir(rostros, config.usuarios)
    except Exception as e:
        print(f"Ocurrió un error al intentar identificar la cara: {e}")
        return Resultado(False, "No se pudo verificar el rostro")
