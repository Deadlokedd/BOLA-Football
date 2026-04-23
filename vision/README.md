# Vision

Subsistema de vision responsable de la calibracion, el etiquetado y la decision de fuera de juego. Puede ejecutarse de forma aislada para trabajar sobre el pipeline visual o lanzarse desde el stack completo mediante `web.vision_bridge`.

## Runtime

El runtime canonico de vision es `./vision/venv` y actualmente usa Python `3.10`.

Si ejecutas el proyecto completo con `./run_all.sh`, ese script resuelve automaticamente el ejecutable de vision mediante:

- `VISION_PYTHON_EXECUTABLE`, si esta definido y es valido.
- `./vision/venv/bin/python`, como ruta por defecto.

## Instalacion

Desde la raiz del repositorio:

```bash
bash vision/scripts/setup.sh
```

Ese script prepara tambien el entorno web, asi que es la forma recomendada cuando vas a trabajar con todo el repositorio.

## Ejecucion local

Flujo normal:

```bash
./vision/venv/bin/python -m vision.src.main
```

Sin correccion de lente:

```bash
./vision/venv/bin/python -m vision.src.main --nlc
```

Tambien puedes exportar el runtime y reutilizarlo desde otros scripts:

```bash
export VISION_PYTHON_EXECUTABLE="$PWD/vision/venv/bin/python"
```

La fuente local ya no se define en `vision/src/domain/settings.py`. `vision` espera que el launcher le proporcione:

- `INPUT_VIDEO_PATH`
- `INPUT_TARGET_SEC`

`run_all.sh` exporta ambas variables y actua como fuente operativa unica. Si intentas arrancar `vision` sin ellas, el proceso falla de forma explicita.

Ejemplo manual:

```bash
INPUT_VIDEO_PATH="$PWD/data/raw/videos/match3_1.mp4" \
INPUT_TARGET_SEC=91 \
./vision/venv/bin/python -m vision.src.main
```

## Integracion con el resto del sistema

- `run_all.sh` valida que el runtime tenga `torch`, `mmpose`, `mmcv` y `PIL`.
- `web.vision_bridge.client` mantiene un worker persistente y evita reinicializar vision en cada peticion.
- La web consume resultados de calibracion, anotaciones y vistas derivadas generadas por este modulo.

## Estructura

- `vision/src/main.py`: punto de entrada CLI del flujo interactivo.
- `vision/src/app/`: orquestacion, workflow, sesiones y logging.
- `vision/src/domain/`: modelos de dominio y configuracion.
- `vision/src/services/`: inferencia, proyeccion y logica principal del pipeline.
- `vision/src/io/`: persistencia, paths y manejo de intrinsecos.
- `vision/src/rendering/`: visualizacion y salidas graficas.
- `vision/src/ui/`: herramientas de calibracion y etiquetado.
- `vision/src/worker.py`: worker reutilizable para integracion con la web.
- `vision/tests/`: cobertura del flujo visual y de sus componentes.

## Desarrollo y pruebas

Ejecutar tests de vision:

```bash
make test-vision
```

O de forma directa:

```bash
QT_QPA_PLATFORM=offscreen ./vision/venv/bin/python -m pytest vision/tests -q
```

Para una comprobacion rapida del runtime desde la raiz:

```bash
make check-imports
make smoke-bridge
```

## Notas utiles

- La opcion `--nlc` es alias de `--no-lens-correction`.
- Si trabajas solo en vision, puedes ignorar la app Reflex y los microservicios HTTP.
- Si el stack completo falla en preflight, revisa primero `.run/logs/preflight.log`.
