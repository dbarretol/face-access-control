"""Captura de la foto con la cámara web."""
import cv2

VENTANA = "Captura de imagen"
ESC = 27


class ErrorCamara(Exception):
    """No se pudo leer la cámara."""


def capturar(cam):
    """Muestra la cámara y devuelve el frame elegido, o None si se cancela.

    La imagen se queda en memoria: nunca se guarda en disco.
    """
    cv2.namedWindow(VENTANA)
    print("Mire fijamente a la cámara. Presione 's' para tomar la foto o 'q' para salir.")

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                raise ErrorCamara("No se pudo leer la cámara. Verifica que esté conectada y libre.")
            cv2.imshow(VENTANA, frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord('s'):
                print("Captura tomada exitosamente.....")
                return frame
            # También se cancela al cerrar la ventana
            if tecla in (ord('q'), ESC) or cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                return None
    finally:
        cv2.destroyAllWindows()
