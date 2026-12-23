"""Gestión de usuarios: listar, registrar y dar de baja."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from acceso.camara import ErrorCamara, capturar
from acceso.configuracion import ErrorConfiguracion, cargar_configuracion
from acceso.usuarios import ErrorUsuarios, comprobar_baja, dar_de_alta, dar_de_baja

CONFIG = Path(__file__).with_name('config.toml')


def leer_imagen(ruta):
    # cv2.imread falla en Windows si la ruta tiene tildes
    try:
        img = cv2.imdecode(np.fromfile(ruta, np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        img = None
    if img is None:
        raise ErrorUsuarios(f"No se pudo leer la imagen {ruta}")
    return img


def fotos_de_archivos(rutas, revisar):
    """Lee y revisa todas las fotos. Si una no sirve, no se registra ninguna."""
    fotos, rechazos = [], []
    for ruta in rutas:
        foto = leer_imagen(ruta)
        motivo = revisar(foto)
        if motivo:
            rechazos.append(f"  {ruta}: {motivo}")
        fotos.append(foto)
    if rechazos:
        raise ErrorUsuarios("No se registró a nadie. Fotos rechazadas:\n" + "\n".join(rechazos))
    return fotos


def fotos_de_camara(cantidad, revisar):
    """Toma fotos hasta reunir las pedidas, o devuelve None si se cancela."""
    fotos = []
    cam = cv2.VideoCapture(0)
    try:
        while len(fotos) < cantidad:
            print(f"Foto {len(fotos) + 1} de {cantidad}. Cambia un poco el ángulo en cada una.")
            foto = capturar(cam)
            if foto is None:
                return None
            motivo = revisar(foto)
            if motivo:
                print(f"Foto rechazada: {motivo}. Inténtalo otra vez.")
            else:
                fotos.append(foto)
    finally:
        cam.release()
    return fotos


def registrar(config, args):
    # Se importa aquí para que listar y baja no carguen TensorFlow
    from acceso.calidad import revisar_foto
    from acceso.identidad import revisar_identidad

    def revisar(foto):
        return revisar_foto(foto, config)

    if args.camara:
        fotos = fotos_de_camara(args.camara, revisar)
        if fotos is None:
            print("Registro cancelado. No se guardó nada")
            return
    else:
        fotos = fotos_de_archivos(args.fotos, revisar)

    print("Comprobando que las fotos son de una sola persona y que no está registrada...")
    motivo = revisar_identidad(fotos, config)
    if motivo:
        raise ErrorUsuarios(f"No se registró a nadie: {motivo}")
    carpeta = dar_de_alta(config, args.nombre, fotos)
    print(f"{args.nombre} registrado en {carpeta} con {len(fotos)} foto(s)")


def baja(config, args):
    comprobar_baja(config, args.carpeta)
    nombre = config.usuarios.get(args.carpeta, 'sin nombre')
    if not args.si:
        respuesta = input(f"Se borrarán las fotos y datos de {args.carpeta} ({nombre}). ¿Continuar? (s/n): ")
        if respuesta.strip().lower() != 's':
            print("Baja cancelada")
            return
    dar_de_baja(config, args.carpeta)
    print(f"{args.carpeta} ({nombre}) dado de baja")


def listar(config, args):
    for carpeta, nombre in sorted(config.usuarios.items()):
        origen = 'local' if carpeta in config.locales else 'config.toml'
        print(f"{carpeta}  {nombre}  ({origen})")


def _cantidad(texto):
    n = int(texto)
    if not 1 <= n <= 20:
        raise argparse.ArgumentTypeError("debe estar entre 1 y 20")
    return n


def crear_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    ordenes = parser.add_subparsers(required=True, metavar='orden')

    p = ordenes.add_parser('listar', help='muestra los usuarios autorizados')
    p.set_defaults(accion=listar)

    p = ordenes.add_parser('registrar', help='registra a una persona con fotos o con la cámara')
    p.add_argument('nombre')
    p.add_argument('fotos', nargs='*', help='archivos de imagen')
    p.add_argument('--camara', type=_cantidad, metavar='N', help='toma N fotos con la cámara')
    p.set_defaults(accion=registrar)

    p = ordenes.add_parser('baja', help='borra a un usuario, sus fotos y sus embeddings')
    p.add_argument('carpeta', help='por ejemplo user008')
    p.add_argument('--si', action='store_true', help='no pide confirmación')
    p.set_defaults(accion=baja)
    return parser


def main(argv=None):
    parser = crear_parser()
    args = parser.parse_args(argv)
    if args.accion is registrar and bool(args.fotos) == bool(args.camara):
        parser.error("indica archivos de fotos o --camara N, una de las dos")
    try:
        args.accion(cargar_configuracion(CONFIG), args)
    except (ErrorConfiguracion, ErrorUsuarios, ErrorCamara) as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
