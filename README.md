# Face Access Control

Control de acceso por reconocimiento facial con [DeepFace](https://github.com/serengil/deepface). Proyecto final de Deep Learning (URP, 2024).

El programa toma una foto con la cámara web, la compara con los usuarios registrados en `my_db` y responde si la persona está autorizada. Si no puede verificar el rostro, deniega el acceso.

> Proyecto académico. No tiene prueba de vida: una foto de un usuario autorizado podría engañarlo.

## Instalación

Requiere Python 3.11 o 3.12 en Windows.

```powershell
uv venv --python 3.12
uv pip install -r requirements.txt
```

La primera ejecución descarga los pesos de los modelos.

## Uso

1. Crea una carpeta por usuario con sus fotos: `my_db/user001/1.png`, `my_db/user001/2.png`...
2. Asigna un nombre a cada carpeta en `user_dict`, dentro de `authorize.py`.
3. Ejecuta el programa desde la raíz del repo y presiona `s` para tomar la foto:

```powershell
.venv\Scripts\python authorize.py
```

## Contenido

| Ruta | Descripción |
|---|---|
| `authorize.py` | Programa principal: Facenet, detector RetinaFace y distancia euclidiana |
| `main.ipynb` | Desarrollo y pruebas que llevaron a `authorize.py` |
| `experimentos/01_practica_deepface.ipynb` | Primeras pruebas: búsqueda y detección de rostros |
| `experimentos/02_emociones_deepface.ipynb` | Captura de cara sonriente y triste, y análisis de emociones |
| `experimentos/03_clasificador_svm.ipynb` | Clasificador SVM sobre embeddings de VGG-Face |
| `experimentos/04_sonrisa_rekognition/` | Detección de sonrisa con AWS Rekognition y S3 (lab de Whizlabs, 2026) |

Los experimentos se conservan como referencia, sin salidas. Algunos usan rutas locales antiguas o fotos que no están en el repo, y el 04 necesita credenciales de AWS.

## Privacidad

Las fotos, los embeddings (`.pkl`) y las capturas son datos biométricos. `.gitignore` los excluye: no los subas.
