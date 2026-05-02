# Scripts

Utilidades operativas del repositorio. Estos scripts no implementan logica de negocio, pero si el flujo de arranque, validacion y limpieza que usa el proyecto a diario.

## Archivos principales

- `run_all_preflight.sh`: funciones auxiliares para validar runtimes y modulos antes del arranque.
- `smoke_web_browser.sh`: levanta el stack con RTSP de prueba y ejecuta el smoke de navegador.
- `smoke_web_browser.py`: automatizacion Selenium usada por el smoke.
- `clean_local_artifacts.sh`: limpieza de caches, resultados y build local.

## `run_all_preflight.sh`

Este script se carga desde `run_all.sh` y no suele ejecutarse a mano. Su responsabilidad es:

- resolver `VISION_PYTHON_EXECUTABLE`
- informar la version de Python usada por web y vision
- comprobar modulos criticos del runtime web
- comprobar modulos criticos del runtime de vision
- escribir trazas de preflight en `.run/logs/preflight.log`

Modulos verificados actualmente:

- web: `reflex`, `fastapi`, `httpx`, `paho.mqtt`, `watchdog`, `uvicorn`
- vision: `torch`, `mmpose`, `mmcv`, `PIL`

## `smoke_web_browser.sh`

Lanza una validacion end-to-end orientada a navegador:

```bash
make smoke-web-browser
```

Lo que hace:

1. verifica que exista `./.venv/bin/python`
2. exporta una configuracion RTMP local para el smoke
3. levanta el stack con `./run_all.sh streaming`
4. ejecuta `scripts/smoke_web_browser.py`
5. detiene servicios al salir

## `clean_local_artifacts.sh`

Limpia artefactos locales sin tocar el codigo fuente.

Uso:

```bash
./scripts/clean_local_artifacts.sh runtime
./scripts/clean_local_artifacts.sh results
./scripts/clean_local_artifacts.sh web-build
./scripts/clean_local_artifacts.sh all
```

Modos:

- `runtime`: elimina `.run`, `.states`, caches Python y estados temporales.
- `results`: elimina resultados generados en `data/results` y locks locales.
- `web-build`: elimina `web/Web/.web`.
- `all`: combina los tres anteriores.

## Recomendaciones

- Usa `make preflight` o `./run_all.sh --preflight-only` antes de depurar un fallo de arranque.
- Si cambias puertos o runtimes, revisa `.run/logs/preflight.log`.
- Si Reflex queda en mal estado tras una ejecucion anterior, `make clean-web-build` suele ser el primer paso util.
