# Face Access Control

Control de acceso por reconocimiento facial con [DeepFace](https://github.com/serengil/deepface). Proyecto final de Deep Learning (URP, 2024).

El programa toma una foto con la cámara web, la compara con los usuarios registrados en `my_db` y responde si la persona está autorizada. Si no puede verificar el rostro, o hay más de uno, deniega el acceso.

> Proyecto académico. Incluye una prueba de vida básica contra fotos y pantallas, sin medir todavía con ataques reales: no lo uses como sistema de seguridad.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/), que instala Python 3.12 si hace falta. Probado en Windows.

```powershell
uv sync                     # programa y tests
uv sync --group notebooks   # también los notebooks
```

La primera ejecución descarga los pesos de los modelos.

## Uso

1. Regístrate con la cámara o con fotos que ya tengas. Cada foto debe tener una sola persona, con el rostro nítido:

```powershell
uv run usuarios.py registrar "Ana" --camara 5
uv run usuarios.py registrar "Ana" foto1.jpg foto2.jpg
```

2. Ejecuta el programa desde la raíz del repo y presiona `s` para tomar la foto (`q` o `Esc` para salir):

```powershell
uv run authorize.py
```

Para ver los usuarios o borrar a uno, con sus fotos y embeddings:

```powershell
uv run usuarios.py listar
uv run usuarios.py baja user008
```

Tampoco se registra a nadie si las fotos no parecen de la misma persona, o si alguna ya se reconoce como otro usuario. Para renovar las fotos de alguien, primero dalo de baja.

Los requisitos están en `config.toml`. Si copias fotos a mano en `my_db`, no se revisan.

## Tests

```powershell
uv run pytest
```

No necesitan cámara ni descargan modelos. Para revisar el código:

```powershell
uv run ruff check
```

## Evaluación

```powershell
uv run evaluar.py                    # con las fotos de my_db
uv run evaluar.py C:\ruta\a\fotos    # otra carpeta, con una subcarpeta por persona
```

Compara modelos y, con 20 personas o más, calibra el umbral con la mitad y lo mide con la otra. La primera vez usa mucha CPU (unos segundos por foto); después reutiliza `evaluacion.json`, que se guarda en la carpeta de fotos y contiene datos biométricos.

Para medir la prueba de vida con tu cámara, poniendo delante a una persona o un ataque:

```powershell
uv run medir_vida.py real        # también: papel, pantalla o video
uv run medir_vida.py resumen
```

Los resultados se acumulan en `vida.csv`, sin imágenes. La prueba se ajusta o se desactiva en la sección `[vida]` de `config.toml`.

## Contenido

| Ruta | Descripción |
|---|---|
| `authorize.py` | Programa principal |
| `usuarios.py` | Registro, lista y baja de usuarios |
| `evaluar.py` | Mide falsos rechazos e intrusos aceptados |
| `medir_vida.py` | Mide la prueba de vida con la cámara |
| `config.toml` | Usuarios de ejemplo, requisitos de registro y modelo: Facenet512, detector RetinaFace y distancia coseno |
| `acceso/` | Módulos: cámara, calidad e identidad de las fotos, reconocimiento, prueba de vida, verificación, decisión, métricas, usuarios y configuración |
| `tests/` | Tests automáticos |
| `ejemplos/` | Fotos para probar el reconocimiento |
| `main.ipynb` | Desarrollo de 2024 que llevó a `authorize.py`. Se conserva como referencia |
| `experimentos/01_practica_deepface.ipynb` | Primeras pruebas: búsqueda y detección de rostros |
| `experimentos/02_emociones_deepface.ipynb` | Captura de cara sonriente y triste, y análisis de emociones |
| `experimentos/03_clasificador_svm.ipynb` | Clasificador SVM sobre embeddings de VGG-Face |
| `experimentos/04_sonrisa_rekognition/` | Detección de sonrisa con AWS Rekognition y S3 (lab de Whizlabs, 2026) |

Los experimentos se conservan como referencia, sin salidas. Algunos usan rutas locales antiguas o fotos que no están en el repo, y el 04 necesita credenciales de AWS.

## Privacidad

`my_db` (`user001` a `user006`) y `ejemplos` contienen fotos de personajes públicos usadas como ejemplo. Las fotos personales (`my_db/user007` y cualquier carpeta nueva), los nombres registrados (`my_db/usuarios.json`) y los embeddings (`.npz` y `evaluacion.json`) están excluidos en `.gitignore`: no los subas. `authorize.py` no guarda en disco las fotos de la webcam.
