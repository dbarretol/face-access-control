"""Mide la precisión con una carpeta de fotos: una subcarpeta por persona."""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from importlib.metadata import version
from pathlib import Path

from acceso.configuracion import ErrorConfiguracion, cargar_configuracion
from acceso.metricas import calibrar, dividir, medir, puntuar
from acceso.usuarios import CACHE_EVALUACION

CONFIG = Path(__file__).with_name('config.toml')
MODELOS = ['Facenet', 'Facenet512', 'ArcFace']
DISTANCIAS = ['cosine', 'euclidean', 'euclidean_l2']
EXTENSIONES = {'.png', '.jpg', '.jpeg'}
MINIMO_PERSONAS = 20
LOTE = 10
VERSION = version('deepface')   # con otra versión, los embeddings pueden cambiar


def procesar(rutas, detector, modelos):
    """Detecta el rostro de cada foto y calcula sus embeddings, como DeepFace.find."""
    from acceso.reconocimiento import DeepFace

    registros = []
    for ruta in rutas:
        registro = {'identity': str(ruta), 'firma': firma(ruta), 'detector': detector, 'version': VERSION,
                    'rostros': 0, 'embeddings': {}}
        try:
            rostros = DeepFace.extract_faces(str(ruta), detector_backend=detector, color_face='bgr')
        except ValueError:
            rostros = []
        registro['rostros'] = len(rostros)
        if len(rostros) == 1:
            for modelo in modelos:
                registro['embeddings'][modelo] = DeepFace.represent(
                    rostros[0]['face'], model_name=modelo, detector_backend='skip')[0]['embedding']
        registros.append(registro)
    return registros


def firma(ruta):
    datos = Path(ruta).stat()
    return [datos.st_size, datos.st_mtime_ns]


def obtener_registros(carpeta, detector, modelos, procesos):
    """Reutiliza lo ya calculado y guarda el avance.

    La baja de un usuario (acceso/usuarios.py) también borra sus embeddings de aquí.
    """
    cache = carpeta / CACHE_EVALUACION
    previos = {}
    if cache.exists():
        previos = {r['identity']: r for r in json.loads(cache.read_bytes())}

    rutas = sorted(p for p in carpeta.glob('*/*') if p.suffix.lower() in EXTENSIONES)
    listos, faltan = {}, []
    for ruta in rutas:
        r = previos.get(str(ruta))
        if (r and r['firma'] == firma(ruta) and r['detector'] == detector and r['version'] == VERSION
                and (r['rostros'] != 1 or set(modelos) <= r['embeddings'].keys())):
            listos[str(ruta)] = r
        else:
            faltan.append(ruta)

    def guardar():
        cache.write_text(json.dumps(list(listos.values())))

    if faltan:
        print(f"Procesando {len(faltan)} fotos...", flush=True)
        lotes = [faltan[i:i + LOTE] for i in range(0, len(faltan), LOTE)]
        with ProcessPoolExecutor(procesos) as grupo:
            tareas = [grupo.submit(procesar, lote, detector, modelos) for lote in lotes]
            for tarea in as_completed(tareas):
                listos.update((r['identity'], r) for r in tarea.result())
                guardar()
                print(f"  {len(listos)}/{len(rutas)}", flush=True)
    elif len(listos) != len(previos):
        guardar()
    return [listos[str(r)] for r in rutas]


def filtrar(registros):
    """Descarta fotos sin un único rostro y personas con menos de dos fotos útiles."""
    utiles = [r for r in registros if r['rostros'] == 1]
    personas = [Path(r['identity']).parent.name for r in utiles]
    pares = [(r, p) for r, p in zip(utiles, personas, strict=True) if personas.count(p) >= 2]
    return [r for r, _ in pares], [p for _, p in pares]


def porcentaje(n, total):
    return f"{n}/{total} ({100 * n / total:.1f} %)"


def mostrar(registros, personas, modelos, distancias, objetivo, umbral_por_defecto):
    print(f"\n{'Modelo':<11}{'Distancia':<14}{'Umbral':>9}  "
          f"{'Falsos rechazos':<20}{'Confundidos':<13}Intrusos aceptados")

    def fila(modelo, distancia, umbral, t):
        print(f"{modelo:<11}{distancia:<14}{umbral:>9.3f}  {porcentaje(t.rechazados, t.fotos):<20}"
              f"{t.confundidos:<13}{porcentaje(t.aceptados, t.fotos)}")

    print("-- Umbral por defecto de DeepFace, con todas las fotos")
    for modelo in modelos:
        embeddings = [r['embeddings'][modelo] for r in registros]
        for distancia in distancias:
            umbral = umbral_por_defecto(modelo, distancia)
            fila(modelo, distancia, umbral, medir(puntuar(embeddings, personas, distancia), umbral))

    if len(set(personas)) < MINIMO_PERSONAS:
        print(f"\nCon menos de {MINIMO_PERSONAS} personas no se calibra: el umbral no sería fiable.")
        return
    print(f"-- Umbral calibrado para {objetivo:.1%} de intrusos en media muestra, y medido en la otra media")
    for modelo in modelos:
        embeddings = [r['embeddings'][modelo] for r in registros]
        ajuste, prueba = dividir(embeddings, personas)
        for distancia in distancias:
            umbral = calibrar(puntuar(*ajuste, distancia), objetivo)
            fila(modelo, distancia, umbral, medir(puntuar(*prueba, distancia), umbral))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('carpeta', nargs='?', type=Path, help='por defecto, la base de config.toml')
    parser.add_argument('--modelos', nargs='+', default=MODELOS)
    parser.add_argument('--distancias', nargs='+', default=DISTANCIAS, choices=DISTANCIAS)
    parser.add_argument('--objetivo', type=float, default=0.01, help='tasa de intrusos para calibrar (0.01 = 1 %%)')
    parser.add_argument('--procesos', type=int, default=1, help='cada uno usa más de 1 GB de memoria')
    args = parser.parse_args(argv)
    if not 0 <= args.objetivo < 1 or args.procesos < 1:
        parser.error("--objetivo va de 0 a 1 y --procesos debe ser 1 o más")
    try:
        config = cargar_configuracion(CONFIG)
    except ErrorConfiguracion as e:
        print(e)
        return 1
    carpeta = args.carpeta or Path(config.base)
    if not carpeta.is_dir():
        print(f"No existe la carpeta {carpeta}")
        return 1

    registros = obtener_registros(carpeta, config.detector, args.modelos, args.procesos)
    utiles, personas = filtrar(registros)
    print(f"{len(utiles)} fotos útiles de {len(registros)}, de {len(set(personas))} personas "
          f"(sin rostro: {sum(r['rostros'] == 0 for r in registros)}, "
          f"con varios: {sum(r['rostros'] > 1 for r in registros)})")
    if len(set(personas)) < 2:
        print("Hacen falta dos personas o más, con al menos dos fotos útiles cada una")
        return 1

    from deepface.modules.verification import find_threshold
    mostrar(utiles, personas, args.modelos, args.distancias, args.objetivo, find_threshold)
    return 0


if __name__ == "__main__":
    sys.exit(main())
