#============================================================
# PROGRAMA DE RECONOCIMIENTO DE USUARIOS AUTORIZADOS
# Autor: David Barreto Lara
#===========================================================
import sys
from pathlib import Path

import cv2

from acceso.camara import ErrorCamara, capturar_varios
from acceso.configuracion import ErrorConfiguracion, cargar_configuracion
from acceso.verificacion import verificar

CONFIG = Path(__file__).with_name('config.toml')


def main():
    try:
        config = cargar_configuracion(CONFIG)
    except ErrorConfiguracion as e:
        print(e)
        return 1

    cam = cv2.VideoCapture(0)
    try:
        while True:
            frames = capturar_varios(cam, config.vida_frames if config.vida else 1)
            if frames is None:
                print("Captura cancelada")
                return 0

            print("Verificando... (la primera vez puede tardar varios minutos)")
            resultado = verificar(frames, config)

            print("###############################################")
            if resultado.autorizado:
                print(f"\t\tBienvenido {resultado.usuario}")
            else:
                print(f"Acceso denegado. {resultado.motivo}")
            print("###############################################")

            respuesta = input("¿Desea realizar otro reconocimiento? (s/n): ")
            if respuesta.strip().lower() != 's':
                return 0
    except ErrorCamara as e:
        print(e)
        return 1
    finally:
        cam.release()


if __name__ == "__main__":
    sys.exit(main())
