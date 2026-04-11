# Vision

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

Para ejecutar el flujo sin aplicar corrección de lente:
```bash
python3.10 -m src.main --nlc
```

## Estructura
- `src/app/`: orquestación y logging
- `src/domain/`: lógica geométrica y modelos de datos
- `src/services/`: inferencia y pipeline de proyección
- `src/io/`: paths y persistencia
- `src/ui/`: herramientas auxiliares temporales para calibración y etiquetado
- `src/rendering/`: visualización de resultados
