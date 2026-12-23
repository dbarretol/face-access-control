# Face Access Control

Control de acceso por reconocimiento facial con [DeepFace](https://github.com/serengil/deepface). Proyecto final de Deep Learning (URP, 2024).

El programa toma una foto con la cámara web, la compara con los usuarios registrados en `my_db` y responde si la persona está autorizada. Si no puede verificar el rostro, o hay más de uno, deniega el acceso.

> Proyecto académico. No tiene prueba de vida: una foto de un usuario autorizado podría engañarlo.

## Instalación

Requiere [uv](https://docs.astral.sh/uv/), que instala Python 3.12 si hace falta. Probado en Windows.

```powershell
uv sync                     # programa y tests
uv sync --group notebooks   # también los notebooks
```

La primera ejecución descarga los pesos de los modelos.

## Uso

1. Pon tus fotos en `my_db/user007` (`1.png`, `2.png`...) o crea una carpeta nueva por usuario. Usa fotos en las que salga una sola persona: se registran todos los rostros que aparezcan. Las carpetas nuevas quedan fuera de git.
2. Asigna un nombre a cada carpeta en la sección `[usuarios]` de `config.toml`. Una carpeta sin nombre nunca se autoriza.
3. Ejecuta el programa desde la raíz del repo y presiona `s` para tomar la foto (`q` o `Esc` para salir):

```powershell
uv run authorize.py
```

## Tests

```powershell
uv run pytest
```

No necesitan cámara ni descargan modelos.

## Contenido

| Ruta | Descripción |
|---|---|
| `authorize.py` | Programa principal |
| `config.toml` | Usuarios autorizados y modelo: Facenet, detector RetinaFace y distancia euclidiana |
| `acceso/` | Módulos: cámara, reconocimiento, decisión y configuración |
| `tests/` | Tests automáticos |
| `ejemplos/` | Fotos para probar el reconocimiento |
| `main.ipynb` | Desarrollo de 2024 que llevó a `authorize.py`. Se conserva como referencia |
| `experimentos/01_practica_deepface.ipynb` | Primeras pruebas: búsqueda y detección de rostros |
| `experimentos/02_emociones_deepface.ipynb` | Captura de cara sonriente y triste, y análisis de emociones |
| `experimentos/03_clasificador_svm.ipynb` | Clasificador SVM sobre embeddings de VGG-Face |
| `experimentos/04_sonrisa_rekognition/` | Detección de sonrisa con AWS Rekognition y S3 (lab de Whizlabs, 2026) |

Los experimentos se conservan como referencia, sin salidas. Algunos usan rutas locales antiguas o fotos que no están en el repo, y el 04 necesita credenciales de AWS.

## Privacidad

`my_db` (`user001` a `user006`) y `ejemplos` contienen fotos de personajes públicos usadas como ejemplo. Las fotos personales (`my_db/user007` y cualquier carpeta nueva) y los embeddings (`.pkl`) están excluidos en `.gitignore`: no los subas. `authorize.py` no guarda en disco las fotos de la webcam.
