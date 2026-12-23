"""Mide la prueba de vida con la cámara: personas reales rechazadas y ataques aceptados.

Guarda los resultados en vida.csv, sin imágenes ni nombres.
"""
import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2

from acceso.camara import ErrorCamara, capturar_varios
from acceso.configuracion import ErrorConfiguracion, cargar_configuracion

CONFIG = Path(__file__).with_name('config.toml')
RESULTADOS = Path(__file__).with_name('vida.csv')
TIPOS = ['real', 'papel', 'pantalla', 'video']


def medir(config, tipo, intentos):
    from acceso.vida import analizar, es_real

    cam = cv2.VideoCapture(0)
    try:
        for i in range(1, intentos + 1):
            print(f"\nIntento {i} de {intentos} ({tipo}). Cambia la distancia, el ángulo o la luz.")
            imagenes = capturar_varios(cam, config.vida_frames)
            if imagenes is None:
                print("Medición cancelada. Los intentos anteriores están guardados")
                return
            frames = [analizar(img, config) for img in imagenes]
            pasa = es_real(frames, config.vida_minimo)
            guardar(tipo, pasa, frames)
            print("Resultado:", "real" if pasa else "ataque",
                  [f"{'real' if f.real else 'falso'} {f.seguridad:.2f}" if f.rostros == 1
                   else f"{f.rostros} rostros" for f in frames])
    finally:
        cam.release()


def guardar(tipo, pasa, frames):
    nuevo = not RESULTADOS.exists()
    with RESULTADOS.open('a', newline='', encoding='utf-8') as f:
        salida = csv.writer(f)
        if nuevo:
            salida.writerow(['fecha', 'tipo', 'pasa', 'frames'])
        detalle = ' '.join(f"{x.rostros}:{int(x.real)}:{x.seguridad:.3f}" for x in frames)
        salida.writerow([datetime.now().isoformat(timespec='seconds'), tipo, int(pasa), detalle])


def resumen():
    if not RESULTADOS.exists():
        print("Todavía no hay mediciones")
        return
    cuentas = defaultdict(lambda: [0, 0])
    with RESULTADOS.open(newline='', encoding='utf-8') as f:
        for fila in csv.DictReader(f):
            cuentas[fila['tipo']][0] += int(fila['pasa'])
            cuentas[fila['tipo']][1] += 1
    for tipo in TIPOS:
        if tipo in cuentas:
            pasan, total = cuentas[tipo]
            texto = f"rechazada {total - pasan} de {total}" if tipo == 'real' else f"aceptado {pasan} de {total}"
            print(f"{'persona real' if tipo == 'real' else 'ataque con ' + tipo}: {texto}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tipo', choices=[*TIPOS, 'resumen'], help='qué se pone delante de la cámara')
    parser.add_argument('--intentos', type=int, default=10)
    args = parser.parse_args(argv)
    if args.intentos < 1:
        parser.error("--intentos debe ser 1 o más")
    try:
        if args.tipo != 'resumen':
            medir(cargar_configuracion(CONFIG), args.tipo, args.intentos)
        resumen()
    except (ErrorConfiguracion, ErrorCamara) as e:
        print(e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
