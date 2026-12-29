# PanoPlan 3D

Aplicación local para estimar planos de interiores a partir de imágenes, panoramas esféricos y videos. Genera una vista 3D interactiva, plano 2D, presupuesto y exportaciones CAD.

## Requisitos

- Python 3.11 y conexión a Internet para instalar dependencias y descargar modelos la primera vez.
- Windows, Linux o macOS. La aceleración NVIDIA es opcional y requiere un controlador compatible con CUDA 12.4.
- Un navegador moderno con WebGL. La ejecución en CPU puede ser más lenta.

## Windows

1. Instala Python 3.11 con el lanzador `py`.
2. Ejecuta `setup_local.bat` para instalar la versión CPU. Para NVIDIA compatible usa `setup_cuda.bat` en su lugar.
3. Ejecuta `iniciar_ia.bat`. El navegador abrirá http://127.0.0.1:8000/.

Mantén abierta la terminal mientras utilizas la aplicación.

## Linux y macOS

```bash
python3.11 scripts/setup.py
python3.11 scripts/run.py
```

En Linux con NVIDIA compatible puedes usar `python3.11 scripts/setup.py --cuda`. En macOS utiliza la instalación CPU.

## Uso

- **Cargar imagen** analiza una foto y genera una planta estimada. Una imagen de proporción cercana a 2:1 se interpreta inicialmente como esférica. El selector de tipo permite corregirlo.
- **Cargar 360°** fuerza el modo equirectangular de esfera completa.
- **Cargar video** analiza hasta 14 fotogramas de un archivo MP4, MOV, AVI, MKV, WebM o M4V de hasta 150 MB.
- **Demo 360°** abre una habitación sintética generada por código.
- Exporta el plano en DXF, la maqueta en GLB u OBJ, un script de Blender o datos JSON. El botón de cotización permite imprimir a PDF.

## Alcance y precisión

La aplicación estima geometría mediante segmentación, detección y reglas geométricas. Los modelos locales incluyen SegFormer, YOLO y, opcionalmente, Depth Anything para panoramas 360°. La distribución utiliza restricciones de espacio y separación entre muebles. Las medidas requieren revisión antes de cualquier uso constructivo.

En video, SIFT y triangulación permiten estimar escala cuando hay textura, traslación y suelo visible. Se supone una cámara nivelada a 1.50 m y un campo vertical de 70°. Si no hay evidencia multivista suficiente, se utiliza un fotograma como referencia y se indica la limitación. Las zonas ocultas son estimaciones. Para captar mejor la habitación, graba lentamente con buena luz y desplazándote lateralmente.

## Privacidad y modelos

El procesamiento de archivos se realiza en el servidor local. Los videos temporales se eliminan al terminar la solicitud. Los pesos no se incluyen en el repositorio y se descargan al usar los modelos por primera vez. La instalación y esas descargas requieren Internet. No se necesita una clave de API externa.

## Pruebas

Windows

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Linux y macOS

```bash
.venv/bin/python -m unittest discover -s tests -v
```

Las pruebas unitarias no descargan modelos. Cubren estimación geométrica, triangulación sintética, consolidación de detecciones y exportación DXF.

## Estructura

- `index.html` y `assets/` contienen la interfaz y el visor Three.js.
- `backend/main.py` expone la API local.
- `backend/vision_ai.py` y `backend/image_inspection.py` implementan el análisis visual.
- `backend/video_geometry.py` procesa los fotogramas y estima escala multivista.
- `backend/exporters.py` genera exportaciones CAD y Blender.
- `scripts/` contiene la instalación y el arranque multiplataforma.
- `tests/` contiene las pruebas automáticas.

## Dependencias y licencias

Three.js se distribuye con su licencia MIT en `assets/vendor/LICENSE`. Las demás bibliotecas y los pesos de modelos tienen sus propias condiciones. Ultralytics ofrece licencias AGPL y comerciales. Revisa las condiciones de cada dependencia y modelo antes de distribuir o utilizar el proyecto comercialmente.
