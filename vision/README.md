# Vision

<p align="center">
  <img src="https://github.com/user-attachments/assets/ebd7a6ee-3608-4bd0-940b-ca758057dbbb" width="45%" alt="Resultado 1">
  <img src="https://github.com/user-attachments/assets/1f5f3c80-2391-422f-b603-599df3baf611" width="45%" alt="Resultado 2">
</p>

## Instalación
### Crear entorno e instalar dependencias
```bash
cd vision/
bash scripts/setup.sh          # GPU con CUDA 12.1
source venv/bin/activate
```

## Uso
### CLI
```bash
python3.10 -m src.main
```

## Estructura
- `src/app/`: orquestación y logging
- `src/domain/`: lógica geométrica y modelos de datos
- `src/services/`: inferencia y pipeline de proyección
- `src/io/`: paths y persistencia
- `src/ui/`: herramientas auxiliares temporales para calibración y etiquetado
- `src/rendering/`: visualización de resultados

## Persistencia
- `data/preload/`: calibración del campo y etiquetas reutilizables
- `data/results/images/`: imágenes generadas
- `data/results/json/`: artefactos de salida del análisis

## Verificación ligera
```bash
PYTHONPATH=vision vision/venv/bin/python -m unittest discover -s vision/tests -v
```
