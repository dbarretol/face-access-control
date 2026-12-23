#============================================================
# PROGRAMA DE RECONOCIMIENTO DE USUARIOS AUTORIZADOS
# Autor: David Barreto Lara
#===========================================================
#%% 1. LIBRERÍAS
import logging
import os
from dataclasses import dataclass
from pathlib import Path

# Oculta los avisos informativos de TensorFlow, no los errores.
# Tiene que ir antes de importar deepface
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import cv2
from deepface import DeepFace


#%% 2. VARIABLES GLOBALES
DET_BACK = 'retinaface'
MODEL = 'Facenet'
DISTANCE = 'euclidean'

db_dir = 'my_db'
VENTANA = "Captura de imagen"

# Solo los usuarios de esta lista pueden ser autorizados
user_dict={'user001':'Scarlet',
           'user002':'Will',
           'user003':'Leonardo',
           'user004':'Gal',
           'user005':'Daniel',
           'user006':'Elijah',
           'user007':'David'}


@dataclass(frozen=True)
class Resultado:
    autorizado: bool
    motivo: str
    usuario: str | None = None
    distancia: float | None = None


#%% 3. FUNCIONES
def IdentifyFace(img, dbPath):
    """Compara una imagen (ruta o array BGR) con la base de usuarios.

    Solo autoriza si hay exactamente un rostro y coincide con un usuario de
    user_dict. Cualquier error deniega el acceso.
    """
    try:
        # Un dataframe por cada rostro detectado en la imagen
        dfs = DeepFace.find(img_path=img,
                            db_path=dbPath,
                            model_name=MODEL,
                            detector_backend=DET_BACK,
                            distance_metric=DISTANCE,
                            silent=True)
    except Exception as e:
        print(f"Ocurrió un error al intentar identificar la cara: {e}")
        return Resultado(False, "No se pudo verificar el rostro")

    if len(dfs) != 1:
        return Resultado(False, f"Debe haber un solo rostro y se detectaron {len(dfs)}")

    coincidencias = dfs[0]
    if coincidencias.empty:
        return Resultado(False, "Usuario no autorizado")

    # Registro con menor distancia. Su carpeta identifica al usuario
    mejor = coincidencias.loc[coincidencias['distance'].idxmin()]
    tag = Path(mejor['identity']).parent.name
    distancia = float(mejor['distance'])

    if tag not in user_dict:
        return Resultado(False, f"La carpeta '{tag}' no está en user_dict", distancia=distancia)

    return Resultado(True, "Usuario autorizado", user_dict[tag], distancia)


def captura_imagen(cam):
    """Muestra la cámara y devuelve el frame elegido, o None si se cancela.

    La imagen se queda en memoria: nunca se guarda en disco.
    """
    cv2.namedWindow(VENTANA)
    print("Mire fijamente a la cámara. Presione 's' para tomar la foto o 'q' para salir.")

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                raise RuntimeError("No se pudo leer la cámara. Verifica que esté conectada y libre.")
            cv2.imshow(VENTANA, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('s'):
                print("Captura tomada exitosamente.....")
                return frame
            # 27 = Esc. También se cancela al cerrar la ventana
            if tecla in (ord('q'), 27) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()


def main():
    cam = cv2.VideoCapture(0)
    try:
        while True:
            frame = captura_imagen(cam)
            if frame is None:
                print("Captura cancelada")
                break

            print("Verificando... (la primera vez puede tardar varios minutos)")
            resultado = IdentifyFace(frame, db_dir)

            print("###############################################")
            if resultado.autorizado:
                print(f"\t\tBienvenido {resultado.usuario}")
            else:
                print(f"Acceso denegado. {resultado.motivo}")
            print("###############################################")

            respuesta = input("¿Desea realizar otro reconocimiento? (s/n): ")
            if respuesta.strip().lower() != 's':
                break
    except RuntimeError as e:
        print(e)
    finally:
        cam.release()


#%% PROGRAMA PRINCIPAL
if __name__ == "__main__":
    main()
