# Referencia Técnica del Proyecto de Detección de Fuera de Juego

## 1. Objetivo del proyecto

Este proyecto implementa una pipeline de visión por computador para estimar la línea de fuera de juego en un frame concreto de un vídeo de fútbol. La aplicación:

1. extrae una ventana temporal corta del vídeo,
2. calibra la relación entre imagen y campo,
3. ejecuta estimación de pose 2D/3D sobre el clip,
4. proyecta partes relevantes del cuerpo al plano del campo,
5. etiqueta manualmente a los jugadores por equipo,
6. calcula la línea del penúltimo defensor,
7. genera visualizaciones y artefactos JSON.

El sistema actual resuelve una **aproximación geométrica simplificada** del fuera de juego. No modela el balón, el instante exacto del pase, la participación en la jugada ni otros matices reglamentarios.

---

## 2. Estructura general del código

```text
vision/
  docs/
    arquitectura_y_flujo.md
  src/
    __init__.py
    main.py
    app/
      __init__.py
      logging.py
      workflow.py
    domain/
      __init__.py
      settings.py
      models.py
      calibration.py
      projection.py
      offside.py
    io/
      __init__.py
      paths.py
      storage.py
      video.py
    services/
      __init__.py
      pose_estimator.py
      offside_pipeline.py
    rendering/
      __init__.py
      visualization.py
    ui/
      __init__.py
      style.py
      pitch_calibration.py
      team_labeling.py
  tests/
    __init__.py
    test_domain_logic.py
```

### Capas principales

- `src/app`: entrada y orquestación de alto nivel.
- `src/domain`: lógica pura del dominio y estructuras de datos.
- `src/io`: acceso a archivos, rutas, vídeo y persistencia.
- `src/services`: inferencia pesada y transformación geométrica de poses.
- `src/rendering`: generación de salidas visuales.
- `src/ui`: herramientas manuales temporales para calibración y etiquetado.
- `tests`: regresión ligera sobre lógica pura.

---

## 3. Flujo de ejecución end-to-end

### 3.1 Diagrama de flujo principal

```mermaid
flowchart TD
    A["`src.main.main()`"] --> B["`configure_logging()`"]
    B --> C["`workflow.run()`"]
    C --> D["`ProjectStorage.prepare_output_dirs()`"]
    D --> E["`ProjectStorage.video_path()`"]
    E --> F["`extract_clip()`"]
    F --> G["`read_frame_by_index()`"]
    G --> H{"¿Hay\npitch_pairs.json?"}
    H -- Sí --> I["`load_pitch_pairs()`"]
    H -- No --> J["`run_pitch_calibration()`"]
    J --> K["`save_pitch_pairs()`"]
    I --> L["`pitch_pairs_to_arrays()`"]
    K --> L
    L --> M["`build_camera_calibration()`"]
    M --> N["`OffsidePipeline.set_calibration()`"]
    N --> O["`OffsidePipeline.process_clip()`"]
    O --> P{"¿Hay\nteam_labels.json válido?"}
    P -- Sí --> Q["`load_team_labels()`"]
    P -- No --> R["`classify_players()`"]
    R --> S["`save_team_labels()`"]
    Q --> T["`compute_offside_decision()`"]
    S --> T
    T --> U["`draw_frame()`"]
    T --> V["`draw_birds_eye()`"]
    U --> W["`save_visualizations()`"]
    V --> W
    T --> X["`save_offside_decision()`"]
    O --> Y["`save_player_projections()`"]
    C --> Z["`_safe_unlink()`"]
```

### 3.2 Diagrama de secuencia resumido

```mermaid
sequenceDiagram
    participant CLI as main.py
    participant APP as workflow.py
    participant STORE as storage.py
    participant VID as video.py
    participant UI1 as pitch_calibration.py
    participant CAL as calibration.py
    participant PIPE as offside_pipeline.py
    participant POSE as pose_estimator.py
    participant UI2 as team_labeling.py
    participant OFF as offside.py
    participant RENDER as visualization.py

    CLI->>APP: run()
    APP->>STORE: prepare_output_dirs()
    APP->>VID: extract_clip()
    APP->>VID: read_frame_by_index()
    APP->>STORE: load_pitch_pairs()
    alt no existe calibración
        APP->>UI1: run_pitch_calibration(frame)
        UI1-->>APP: pitch_pairs
        APP->>STORE: save_pitch_pairs()
    end
    APP->>CAL: build_camera_calibration(...)
    APP->>PIPE: set_calibration(...)
    APP->>PIPE: process_clip(clip, frame_index)
    PIPE->>POSE: process_frame(frame) x N frames
    POSE-->>PIPE: keypoints 2D/3D alineados
    PIPE-->>APP: FrameProcessingResult
    APP->>STORE: load_team_labels()
    alt no existen o no cuadran
        APP->>UI2: classify_players(frame, players)
        UI2-->>APP: labels
        APP->>STORE: save_team_labels()
    end
    APP->>OFF: compute_offside_decision(players, labels)
    APP->>RENDER: draw_frame(...)
    APP->>RENDER: draw_birds_eye(...)
    APP->>STORE: save_*()
```

### 3.3 Secuencia operacional detallada

1. `src/main.py` arranca el programa.
2. `src/app/logging.py` configura el logging centralizado.
3. `src/app/workflow.py` crea el almacenamiento y limpia resultados previos.
4. Se resuelve el vídeo de entrada desde `data/raw/videos`.
5. `src/io/video.py` extrae un clip corto que termina en `TARGET_SEC`.
6. Se lee el frame objetivo dentro de ese clip.
7. Se intenta reutilizar una calibración de campo cacheada.
8. Si no existe, `src/ui/pitch_calibration.py` pide al usuario seleccionar correspondencias imagen-campo.
9. `src/domain/calibration.py` calcula homografía y centro de cámara.
10. `src/services/offside_pipeline.py` procesa el clip completo.
11. `src/services/pose_estimator.py` ejecuta MMPose para cada frame.
12. En el frame objetivo se proyectan keypoints relevantes al césped.
13. Se cargan etiquetas de equipo o se lanzan con `src/ui/team_labeling.py`.
14. `src/domain/offside.py` calcula la línea del fuera de juego usando el penúltimo defensor.
15. `src/rendering/visualization.py` genera una imagen anotada y una vista cenital.
16. `src/io/storage.py` guarda imágenes, JSON y cachés reutilizables.
17. `workflow.py` elimina el clip temporal.

---

## 4. Modelo conceptual del problema

### 4.1 Supuestos operativos actuales

- El ataque se considera fijo en el eje `+X`.
- `team_a` es el equipo atacante.
- `team_b` es el equipo defensor.
- La línea se calcula con el **penúltimo defensor**.
- La parte relevante del atacante no es el bbox, sino el punto corporal proyectado con mayor `x`.
- Se usa pose 3D para corregir la caída al suelo de keypoints elevados.

### 4.2 Limitaciones conocidas

- No se detecta el instante exacto del pase.
- No se modela el balón.
- No se distingue participación activa en la jugada.
- La dirección del ataque no se infiere automáticamente.
- Las etiquetas de equipo siguen siendo manuales.

---

## 5. Diagrama de clases y relaciones

```mermaid
classDiagram
    class PitchPair {
        +int point_id
        +tuple image_point
        +tuple pitch_point
        +from_dict(data) PitchPair
        +to_dict() dict
    }

    class CameraCalibration {
        +ndarray homography
        +ndarray camera_center
        +list pitch_pairs
    }

    class PlayerProjection {
        +int index
        +ndarray keypoints_2d
        +ndarray keypoints_body17
        +ndarray keypoints_3d
        +dict foot_pixels
        +str anchor_name
        +ndarray anchor_pitch_xy
        +dict projected_keypoints
        +ndarray bbox
        +float bbox_score
        +max_projected_x() float
        +max_projected_keypoint_name() str
    }

    class AttackerState {
        +bool is_offside
        +float max_x
        +str keypoint_name
    }

    class OffsideDecision {
        +float offside_x
        +int last_defender_index
        +dict attackers
    }

    class FrameProcessingResult {
        +ndarray frame
        +list players
        +dict timings
    }

    class ProjectStorage {
        +prepare_output_dirs()
        +video_path(filename) Path
        +load_pitch_pairs() list
        +save_pitch_pairs(pitch_pairs)
        +load_team_labels() list
        +save_team_labels(labels)
        +save_visualizations(annotated_frame, birds_eye)
        +save_player_projections(players)
        +save_offside_decision(decision)
    }

    class PoseEstimator {
        +CAUSAL
        +process_frame(frame) dict|None
        -_patch_inferencer()
        -_enable_half_precision_if_available()
        +_wholebody133_to_h36m17(keypoints, pose_lift_dataset) ndarray
    }

    class OffsidePipeline {
        +timings
        +set_calibration(calibration)
        +process_clip(clip_path, frame_index) FrameProcessingResult
        -_project_players(pose_result, calibration) list
        -_require_calibration() CameraCalibration
    }

    CameraCalibration --> PitchPair
    FrameProcessingResult --> PlayerProjection
    OffsideDecision --> AttackerState
    OffsidePipeline --> CameraCalibration
    OffsidePipeline --> PoseEstimator
    ProjectStorage --> PitchPair
```

---

## 6. Detalle por archivo y por función

## 6.1 Paquete raíz

### `src/__init__.py`

**Rol**

- Marca `src` como paquete Python del subsistema de visión.

**Contenido**

- No define funciones ni clases.
- Solo describe el paquete a nivel de módulo.

### `src/main.py`

**Rol**

- Entry point CLI del proyecto.

**Funciones**

- `main() -> None`
  - Configura el logging local llamando a `configure_logging()`.
  - Delega toda la ejecución real a `run()`.
  - No contiene lógica de negocio.

---

## 6.2 Capa `app`

### `src/app/__init__.py`

**Rol**

- Marca la capa de aplicación.

**Contenido**

- Sin funciones ni clases.

### `src/app/logging.py`

**Rol**

- Centraliza el formato de logs para no tener `print()` dispersos.

**Constantes**

- `_LOG_FORMAT`: formato unificado del mensaje.
- `_DATE_FORMAT`: formato de hora.

**Funciones**

- `configure_logging(level: int = logging.INFO) -> None`
  - Configura el logger raíz del proceso.
  - Usa `logging.basicConfig(..., force=True)` para sobrescribir configuraciones previas.

- `log_step(logger: logging.Logger, title: str) -> None`
  - Emite una cabecera visual de etapa.
  - Se usa en `workflow.py` para marcar bloques como `Calibration`, `Rendering`, etc.

### `src/app/workflow.py`

**Rol**

- Orquesta toda la pipeline end-to-end.
- Es la pieza que más claramente describe el orden real de ejecución.

**Funciones**

- `run() -> None`
  - Crea `ProjectStorage`.
  - Prepara directorios de salida.
  - Resuelve el vídeo fuente.
  - Crea `OffsidePipeline`.
  - Extrae un clip corto alrededor del instante objetivo.
  - Lee el frame objetivo.
  - Reutiliza o solicita calibración manual.
  - Construye `CameraCalibration`.
  - Inyecta la calibración en el pipeline.
  - Procesa el clip para obtener `FrameProcessingResult`.
  - Reutiliza o solicita etiquetas manuales de equipo.
  - Calcula `OffsideDecision`.
  - Genera imágenes con `draw_frame()` y `draw_birds_eye()`.
  - Guarda resultados persistentes e imágenes.
  - Limpia el clip temporal incluso si hay error.

- `_safe_unlink(path: Path) -> None`
  - Borra un archivo temporal si existe.
  - Si falla, registra un warning y no aborta el programa.

---

## 6.3 Capa `domain`

### `src/domain/__init__.py`

**Rol**

- Reexporta las dataclasses principales del dominio.

**Contenido**

- `AttackerState`
- `CameraCalibration`
- `FrameProcessingResult`
- `OffsideDecision`
- `PitchPair`
- `PlayerProjection`

No define lógica adicional.

### `src/domain/settings.py`

**Rol**

- Reúne la configuración estática del proyecto.

**Bloques de constantes**

- Configuración de pose:
  - `POSE2D_MODEL`
  - `POSE3D_MODEL`
  - `KEYPOINT_SCORE_THRESHOLD`

- Configuración del vídeo:
  - `VIDEO_FILE`
  - `TARGET_SEC`
  - `VIDEO_FPS`
  - `WINDOW_SIZE`

- Índices de keypoints:
  - `ANKLE_LEFT_INDEX`
  - `ANKLE_RIGHT_INDEX`
  - `HEEL_LEFT_INDEX_WB`
  - `HEEL_RIGHT_INDEX_WB`

- Keypoints relevantes para fuera de juego:
  - `OFFSIDE_RELEVANT_KEYPOINTS`

- Etiquetas semánticas:
  - `ATTACKING_TEAM_LABEL`
  - `DEFENDING_TEAM_LABEL`
  - `REFEREE_LABEL`
  - `OTHER_LABEL`
  - `TEAM_LABELS`

- Geometría del campo:
  - `FIELD_LENGTH`
  - `FIELD_WIDTH`
  - `PENALTY_AREA_LENGTH`
  - `PENALTY_AREA_WIDTH`
  - `GOAL_AREA_LENGTH`
  - `GOAL_AREA_WIDTH`
  - `CENTER_CIRCLE_RADIUS`
  - `PENALTY_SPOT_DISTANCE`

- Mapa de puntos de referencia del campo:
  - `PITCH_REFERENCE_POINTS`

Este archivo no define funciones, pero condiciona casi todas las demás capas.

### `src/domain/models.py`

**Rol**

- Define las estructuras de datos compartidas del proyecto.

**Clases**

- `PitchPair`
  - Representa una correspondencia entre un punto clicado en la imagen y su coordenada real en el campo.
  - Campos:
    - `point_id`
    - `image_point`
    - `pitch_point`

  **Métodos**

  - `PitchPair.from_dict(data: dict) -> PitchPair`
    - Acepta tanto el formato JSON actual como uno legacy.
    - Convierte tipos a `int` y `float`.

  - `PitchPair.to_dict() -> dict[str, object]`
    - Serializa el objeto a un diccionario apto para JSON.

- `CameraCalibration`
  - Contenedor de calibración.
  - Campos:
    - `homography`
    - `camera_center`
    - `pitch_pairs`

- `PlayerProjection`
  - Modelo completo de un jugador proyectado.
  - Contiene pose 2D, pose 3D, ancla elegida, bbox y keypoints proyectados al suelo.

  **Métodos**

  - `max_projected_x() -> float`
    - Devuelve el valor `x` máximo entre todos los keypoints proyectados del jugador.
    - Es el criterio usado por la lógica de fuera de juego.

  - `max_projected_keypoint_name() -> str`
    - Devuelve el nombre del keypoint cuyo `x` proyectado es máximo.
    - Falla con `ValueError` si no hay proyecciones.

- `AttackerState`
  - Estado de un atacante frente a la línea.
  - Campos:
    - `is_offside`
    - `max_x`
    - `keypoint_name`

- `OffsideDecision`
  - Resultado final del cálculo de fuera de juego.
  - Campos:
    - `offside_x`
    - `last_defender_index`
    - `attackers`

- `FrameProcessingResult`
  - Resultado intermedio del procesamiento del clip.
  - Campos:
    - `frame`
    - `players`
    - `timings`

**Funciones**

- `pitch_pairs_to_arrays(pitch_pairs: Iterable[PitchPair]) -> tuple[np.ndarray, np.ndarray]`
  - Convierte una colección de `PitchPair` a arrays NumPy.
  - Se usa directamente antes de calcular homografía y `solvePnP`.

### `src/domain/calibration.py`

**Rol**

- Encapsula la geometría de calibración cámara-campo.

**Funciones**

- `calculate_homography(image_points: np.ndarray, pitch_points: np.ndarray) -> np.ndarray`
  - Calcula una homografía con `cv2.findHomography`.
  - Convierte puntos de imagen a coordenadas del campo.
  - Lanza error si OpenCV no puede estimarla.

- `transform_point(homography: np.ndarray, pixel_uv: np.ndarray) -> np.ndarray`
  - Aplica una homografía a un punto 2D de imagen.
  - Se usa continuamente durante la proyección de jugadores.

- `compute_camera_center(image_points, pitch_points, image_width, image_height) -> np.ndarray`
  - Construye una cámara pinhole simplificada.
  - Convierte puntos del campo a 3D con `z = 0`.
  - Usa `cv2.solvePnP` para estimar pose extrínseca.
  - Devuelve la huella del centro de cámara proyectada en el plano del campo.

- `build_camera_calibration(...) -> CameraCalibration`
  - Función de alto nivel que agrupa:
    - cálculo de homografía,
    - cálculo de centro de cámara,
    - empaquetado final en `CameraCalibration`.

### `src/domain/projection.py`

**Rol**

- Contiene la corrección geométrica que proyecta keypoints elevados al plano del suelo.

**Funciones**

- `project_ground_point(camera_center, anchor_pitch_xy, apparent_ground_point, planar_distance) -> np.ndarray`
  - Recibe:
    - centro de cámara,
    - ancla del jugador en el campo,
    - proyección aparente del keypoint por homografía,
    - distancia planar estimada desde la pose 3D.
  - Resuelve la intersección entre:
    - el rayo desde cámara hacia la proyección aparente,
    - y la circunferencia centrada en el ancla con radio `planar_distance`.
  - Si la ecuación es degenerada o no tiene intersección útil, usa una aproximación estable.

### `src/domain/offside.py`

**Rol**

- Implementa la regla simplificada de fuera de juego.

**Funciones**

- `compute_offside_decision(players, labels, attacking_team, defending_team) -> OffsideDecision | None`
  - Filtra defensores según `labels`.
  - Ordena defensores por su `max_projected_x()` descendente.
  - Toma el segundo defensor más adelantado como referencia de línea.
  - Recorre atacantes y marca `is_offside` si su `max_x` supera `offside_x`.
  - Devuelve `None` si no hay al menos dos defensores válidos.

- `_label_at(labels, index) -> str | None`
  - Acceso seguro a la lista de etiquetas.
  - Evita errores cuando el número de labels cacheados no coincide con el número de jugadores detectados.

---

## 6.4 Capa `io`

### `src/io/__init__.py`

**Rol**

- Marca el paquete de entrada/salida.

### `src/io/paths.py`

**Rol**

- Centraliza rutas absolutas derivadas del root del proyecto.

**Constantes**

- `PACKAGE_DIR`
- `PROJECT_ROOT`
- `IMAGES_DIR`
- `VIDEOS_DIR`
- `PRELOAD_DIR`
- `RESULTS_DIR`
- `RESULTS_IMAGES_DIR`
- `RESULTS_JSON_DIR`

No define funciones.

### `src/io/video.py`

**Rol**

- Gestiona el recorte temporal del vídeo y la lectura puntual de frames.

**Funciones**

- `extract_clip(video_path, target_sec, num_frames, fps) -> tuple[Path, int]`
  - Crea un archivo temporal `.mp4`.
  - Calcula `start_sec` de forma que el clip termine en `target_sec`.
  - Llama a `ffmpeg` con parámetros rápidos de extracción.
  - Devuelve:
    - ruta del clip temporal,
    - índice del frame objetivo dentro de ese clip.

- `read_frame_by_index(video_path, frame_index) -> np.ndarray`
  - Abre el vídeo con OpenCV.
  - Sitúa el cursor en un frame concreto.
  - Devuelve la imagen leída.

### `src/io/storage.py`

**Rol**

- Implementa la persistencia de entradas reutilizables y salidas generadas.

**Clase `ProjectStorage`**

- `__init__(self) -> None`
  - Resuelve y guarda las rutas importantes:
    - `preload_dir`
    - `results_dir`
    - `visualizations_dir`
    - `results_json_dir`
    - `pitch_pairs_path`
    - `team_labels_path`

- `prepare_output_dirs(self) -> None`
  - Limpia resultados previos.
  - Conserva `preload` para reutilizar inputs manuales.

- `video_path(self, filename: str) -> Path`
  - Devuelve la ruta de un vídeo crudo dentro de `data/raw/videos`.

- `load_pitch_pairs(self) -> list[PitchPair] | None`
  - Lee `pitch_pairs.json` si existe.
  - Reconstruye objetos `PitchPair`.

- `save_pitch_pairs(self, pitch_pairs: Sequence[PitchPair]) -> None`
  - Serializa y guarda los pares de calibración.

- `load_team_labels(self) -> list[str | None] | None`
  - Carga etiquetas manuales desde `team_labels.json`.

- `save_team_labels(self, labels: Sequence[str | None]) -> None`
  - Persiste etiquetas manuales para futuras ejecuciones.

- `save_visualizations(self, annotated_frame, birds_eye) -> None`
  - Guarda las dos imágenes de salida principales.

- `save_player_projections(self, players) -> None`
  - Exporta la lista de `PlayerProjection` a JSON.

- `save_offside_decision(self, decision) -> None`
  - Exporta la decisión final a JSON.

**Funciones auxiliares del módulo**

- `_reset_directory(path: Path) -> None`
  - Elimina un directorio si existe y lo recrea limpio.

- `_save_image(path: Path, image: np.ndarray) -> None`
  - Guarda una imagen con OpenCV, asegurando el directorio padre.

- `_save_json(data: Any, path: Path) -> None`
  - Guarda JSON formateado con UTF-8.

- `_load_json(path: Path) -> Any`
  - Carga JSON desde disco.

- `_to_json_compatible(value: Any) -> Any`
  - Convierte dataclasses, arrays NumPy y escalares NumPy a tipos serializables.
  - Es la pieza clave para poder exportar `PlayerProjection` y `OffsideDecision`.

---

## 6.5 Capa `services`

### `src/services/__init__.py`

**Rol**

- Marca el paquete de servicios.

### `src/services/pose_estimator.py`

**Rol**

- Encapsula MMPose y adapta su salida a las necesidades del proyecto.
- Es el módulo técnicamente más delicado del sistema.

**Clase `PoseEstimator`**

- `CAUSAL = True`
  - Indica que el frame objetivo se toma al final de la ventana temporal.

- `__init__(self) -> None`
  - Crea `MMPoseInferencer`.
  - Aplica varios parches internos.
  - Activa fp16 si hay CUDA disponible.

- `process_frame(self, frame: np.ndarray) -> dict | None`
  - Ejecuta inferencia sobre un frame.
  - Recupera resultados 2D y 3D desde buffers internos de MMPose.
  - Reordena arrays por `track_id` cuando es posible.
  - Recorta estructuras si llegan desalineadas.
  - Devuelve un diccionario con:
    - `keypoints_3d`
    - `keypoint_scores_3d`
    - `keypoints_2d`
    - `keypoint_scores_2d`
    - `bboxes`
    - `bbox_scores`

- `_patch_inferencer(self) -> None`
  - Monkey-patchea el inferencer interno para que se comporte como requiere la aplicación.
  - Ajusta:
    - extracción causal de secuencias,
    - longitud de ventana,
    - conversión `wholebody133 -> h36m17`,
    - guardado explícito de keypoints 2D,
    - alineación por `track_id`,
    - shape de datos esperada por la pipeline interna.

  **Funciones internas relevantes creadas dentro de `_patch_inferencer`**

  - `patched_pipeline(data_info: dict) -> dict`
    - Corrige tensores de target cuando el número de pasos temporales no coincide.

  - `saving_keypoint_converter(keypoints: np.ndarray, **kwargs) -> np.ndarray`
    - Guarda los keypoints 2D previos a la conversión para reutilizarlos después.

  - `patched_forward(inner_inferencer, inputs, disable_rebase_keypoint=False)`
    - Reescribe el `forward` del pose lifter.
    - Toma solo el frame objetivo de la ventana.
    - Reordena ejes 3D.
    - Opcionalmente rebasea altura.
    - Ordena resultados por `track_id`.
    - Fusiona muestras con `merge_data_samples`.

- `_enable_half_precision_if_available(self) -> None`
  - Si hay CUDA:
    - mueve modelos a GPU,
    - envuelve `test_step` 2D y 3D en `autocast(fp16)`.
  - Si no hay CUDA, deja trazado un log informativo y no fuerza nada.

  **Funciones internas relevantes creadas dentro de `_enable_half_precision_if_available`**

  - `autocasted_test_step_2d(batch)`
    - Ejecuta el modelo 2D bajo `torch.cuda.amp.autocast`.

  - `autocasted_test_step_3d(batch)`
    - Ejecuta el modelo 3D bajo `torch.cuda.amp.autocast`.

- `_wholebody133_to_h36m17(keypoints, pose_lift_dataset="h36m") -> np.ndarray`
  - Método estático.
  - Reduce el esqueleto `wholebody` a los primeros 17 puntos corporales.
  - Después llama a `convert_keypoint_definition`.

### `src/services/offside_pipeline.py`

**Rol**

- Une la salida de poses con la geometría del campo para producir `PlayerProjection`.

**Clase `OffsidePipeline`**

- `__init__(self, estimator: PoseEstimator | None = None) -> None`
  - Permite inyectar un estimador personalizado o usa `PoseEstimator` por defecto.
  - Inicializa:
    - `_estimator`
    - `_calibration`
    - `timings`

- `set_calibration(self, calibration: CameraCalibration) -> None`
  - Guarda la calibración que se usará durante la proyección.

- `process_clip(self, clip_path, frame_index) -> FrameProcessingResult`
  - Abre el clip con OpenCV.
  - Recorre todos los frames del clip.
  - Llama a `PoseEstimator.process_frame()` en cada uno.
  - Conserva el frame y el resultado de pose del índice objetivo.
  - Proyecta jugadores solo para el frame objetivo.
  - Calcula tiempos agregados de pose y proyección.
  - Devuelve `FrameProcessingResult`.

- `_project_players(self, pose_result, calibration) -> list[PlayerProjection]`
  - Extrae arrays 2D, 3D, scores y bboxes del resultado de pose.
  - Itera por jugador.
  - Elige un ancla de apoyo con `_select_anchor_point()`.
  - Proyecta el ancla al campo con `transform_point()`.
  - Para cada keypoint relevante:
    - proyecta su pixel aparente al campo,
    - calcula su distancia planar respecto al ancla desde la pose 3D,
    - corrige su posición con `project_ground_point()`.
  - Construye un `PlayerProjection` por jugador.

- `_require_calibration(self) -> CameraCalibration`
  - Garantiza que `set_calibration()` fue llamado antes de procesar.

**Función auxiliar del módulo**

- `_select_anchor_point(keypoints_2d, keypoint_scores_2d) -> tuple[str, np.ndarray, int]`
  - Intenta usar primero el talón izquierdo o derecho si su score supera el umbral.
  - Si no hay talones fiables, usa el mejor tobillo disponible.
  - Devuelve:
    - nombre del ancla,
    - pixel 2D del ancla,
    - índice 3D asociado para referenciar la pose.

---

## 6.6 Capa `rendering`

### `src/rendering/__init__.py`

**Rol**

- Marca el paquete de renderizado.

### `src/rendering/visualization.py`

**Rol**

- Genera las salidas visuales finales.

**Funciones principales**

- `draw_frame(image, players, homography, labels=None, offside_decision=None) -> np.ndarray`
  - Dibuja sobre el frame original:
    - la línea de fuera de juego,
    - un aro aproximado por jugador,
    - el keypoint más adelantado,
    - la etiqueta `ON/OFF` de atacantes.
  - Si hay labels y decisión, filtra a atacantes/defensores y destaca al defensor clave.

- `draw_birds_eye(players, labels=None, offside_decision=None, pitch_length=..., pitch_width=..., pixels_per_metre=10.0, margin=40) -> np.ndarray`
  - Dibuja una vista cenital del campo.
  - Representa jugadores, línea de fuera de juego y estado `ON/OFF`.

**Funciones auxiliares**

- `_pitch_to_canvas(pitch_xy, scale, margin, canvas_height) -> tuple[int, int]`
  - Convierte coordenadas del campo a píxeles de la vista cenital.

- `_pitch_to_image(inverse_homography, pitch_xy) -> tuple[int, int] | None`
  - Reproyecta un punto del campo a imagen usando la homografía inversa.

- `_in_pitch(pitch_xy) -> bool`
  - Comprueba si un punto cae dentro de los límites del campo.

- `_in_image(point, image) -> bool`
  - Comprueba si un punto cae dentro de la imagen.

- `_player_pitch_center(player) -> tuple[float, float]`
  - Calcula el centro medio de los keypoints proyectados de un jugador.

- `_player_pitch_radius(player, center, margin_m) -> float`
  - Calcula un radio aproximado para dibujar un aro alrededor del jugador en campo.

- `_project_circle_on_frame(inverse_homography, center_pitch, radius_m, n_points=36) -> np.ndarray | None`
  - Muestrea una circunferencia en coordenadas de campo y la reprojecta sobre la imagen.

- `_draw_pitch_lines(canvas, scale, margin, canvas_height) -> None`
  - Dibuja las líneas reglamentarias del campo en la vista cenital.

- `_player_color(player_index, label, is_key_defender, labels_active) -> tuple[int, int, int]`
  - Selecciona color por jugador o por rol semántico.

- `_draw_state_tag(canvas, anchor, is_offside, onside_color) -> None`
  - Dibuja la etiqueta visual `OFF` u `ON`.

- `_label_for_player(labels, player_index) -> str | None`
  - Accede de forma segura a la etiqueta de un jugador.

---

## 6.7 Capa `ui`

### `src/ui/__init__.py`

**Rol**

- Marca el paquete de herramientas manuales temporales.

### `src/ui/style.py`

**Rol**

- Biblioteca compartida de estilo para UIs OpenCV.

**Constantes visuales**

- `COLOR_BG`
- `COLOR_PANEL`
- `COLOR_PANEL_ALT`
- `COLOR_BORDER`
- `COLOR_TEXT`
- `COLOR_TEXT_MUTED`
- `COLOR_ACCENT`
- `COLOR_WARNING`
- `COLOR_DANGER`
- `COLOR_WHITE`
- `COLOR_GRASS_DARK`
- `COLOR_GRASS_LIGHT`
- `FONT`

**Funciones**

- `draw_panel(canvas, top_left, size, fill_color, alpha=0.92, border_color=COLOR_BORDER) -> None`
  - Dibuja un rectángulo semitransparente.

- `draw_badge(canvas, text, origin, fill_color, text_color=COLOR_WHITE, scale=0.48, padding=(8, 6)) -> tuple[int, int, int, int]`
  - Dibuja una pastilla compacta con texto.
  - Devuelve el bounding box generado.

- `draw_status_box(canvas, text, origin=(16, 16), fill_color=(0, 0, 0), text_color=COLOR_WHITE, scale=0.5) -> tuple[int, int, int, int]`
  - Wrapper minimalista sobre `draw_badge()` para estados cortos.

- `draw_keycap(canvas, label, origin, fill_color=(0, 0, 0), text_color=COLOR_WHITE, scale=0.5) -> tuple[int, int]`
  - Dibuja una tecla visual tipo keycap.

- `draw_controls_bar(canvas, controls, bottom_margin=16, key_fill=(0, 0, 0)) -> None`
  - Dibuja una barra horizontal de controles en la parte inferior izquierda.

- `draw_progress_bar(canvas, origin, size, progress, fill_color=COLOR_ACCENT, track_color=COLOR_PANEL_ALT) -> None`
  - Dibuja una barra de progreso compacta.

- `draw_section_title(canvas, title, subtitle, origin, title_scale=0.82, subtitle_scale=0.48) -> None`
  - Dibuja un bloque de título y subtítulo.

- `draw_grass_background(canvas) -> None`
  - Rellena un canvas con franjas de césped.
  - Es reutilizable, aunque no forma parte del flujo actual principal.

- `create_panel_canvas(width, height, color=COLOR_BG) -> np.ndarray`
  - Crea un canvas plano de color uniforme.

- `stack_with_margin(left, right, gap=18, background=COLOR_BG) -> np.ndarray`
  - Combina dos paneles horizontalmente con separación configurable.

### `src/ui/pitch_calibration.py`

**Rol**

- UI manual para seleccionar correspondencias entre imagen y campo 2D.

**Constantes**

- `_PITCH_PAD`
- `_MIN_CALIBRATION_POINTS`
- `_CONFIRMED_POINT_COLOR`
- `_PENDING_POINT_COLOR`

**Funciones**

- `_selection_color(point_id, confirmed_ids, current_click_id) -> tuple[int, int, int]`
  - Devuelve el color visual de un punto del campo de referencia según su estado:
    - confirmado,
    - pendiente,
    - neutro.

- `draw_reference_pitch(selections=None, current_click_id=None) -> np.ndarray`
  - Dibuja el campo 2D de referencia con IDs de puntos calibrables.
  - Pinta en distinto color los puntos ya confirmados y el punto actualmente pendiente.

- `run_pitch_calibration(image: np.ndarray) -> list[PitchPair] | None`
  - Lanza la UI OpenCV de calibración.
  - Muestra:
    - imagen real a la izquierda,
    - campo 2D de referencia a la derecha.
  - Permite:
    - hacer clic en un punto de la imagen,
    - escribir el ID del punto del campo,
    - confirmar con `Enter`,
    - deshacer con `Z`,
    - abortar con `Esc`.
  - Devuelve la lista de `PitchPair` o `None` si se cancela.

  **Funciones locales internas dentro de `run_pitch_calibration`**

  - `rebuild_reference() -> None`
    - Reconstruye el panel derecho del campo 2D con el estado visual actualizado.

  - `on_mouse(event, x_value, y_value, _flags, _param) -> None`
    - Callback de OpenCV para clicks sobre la imagen izquierda.
    - Registra el punto pendiente de etiquetar.

- `_draw_calibration_overlay(canvas, selections, current_click, typed_id) -> None`
  - Dibuja el estado mínimo de la calibración en la esquina superior izquierda.

### `src/ui/team_labeling.py`

**Rol**

- UI manual para asignar cada jugador detectado a un rol:
  - `team_a`
  - `team_b`
  - `referee`
  - `other`

**Constantes**

- `LABEL_COLORS`
  - Color por etiqueta.

- `LABEL_KEYS`
  - Mapeo de teclas a etiquetas.

**Funciones**

- `classify_players(frame, players) -> list[str | None] | None`
  - Lanza la UI de etiquetado manual.
  - Selecciona jugador con click del ratón.
  - Asigna etiqueta con `A/B/R/O`.
  - Deshace con `Z`.
  - Confirma con `Enter`.
  - Cancela con `Esc`.
  - Devuelve la lista de etiquetas o `None` si el usuario aborta.

  **Función local interna dentro de `classify_players`**

  - `on_mouse(event, x_value, y_value, _flags, state) -> None`
    - Selecciona el jugador más cercano al click según el centro del bbox.

- `_bbox_center(bbox: np.ndarray) -> tuple[int, int]`
  - Calcula el centro 2D del bbox del jugador.

- `_draw_state(canvas, players, labels, selected_index) -> None`
  - Dibuja cada jugador como punto coloreado.
  - Resalta el jugador seleccionado con un aro.

- `_draw_overlay(canvas, players, labels) -> None`
  - Dibuja el estado de asignación y la barra de controles.

---

## 6.8 Tests

### `tests/__init__.py`

**Rol**

- Marca el paquete de tests.

### `tests/test_domain_logic.py`

**Rol**

- Ejecuta regresión ligera sobre lógica pura sin depender de MMPose ni GPU.

**Funciones auxiliares**

- `_player(index: int, projected_x: float) -> PlayerProjection`
  - Crea un `PlayerProjection` sintético mínimo para tests.

**Clases de test**

- `OffsideLogicTests(unittest.TestCase)`

  **Métodos**

  - `test_penultimate_defender_sets_the_line(self) -> None`
    - Verifica que la línea la fija el penúltimo defensor.

  - `test_attackers_beyond_the_line_are_flagged(self) -> None`
    - Verifica que un atacante por delante de la línea se marca como fuera de juego.

- `ProjectionTests(unittest.TestCase)`

  **Métodos**

  - `test_projection_prefers_the_intersection_inside_the_visible_segment(self) -> None`
    - Verifica la corrección geométrica de `project_ground_point()`.

- `PitchPairTests(unittest.TestCase)`

  **Métodos**

  - `test_pitch_pair_accepts_legacy_json_shape(self) -> None`
    - Verifica compatibilidad con JSON legado de `PitchPair`.

---

## 7. Dependencias internas entre módulos

```mermaid
flowchart LR
    MAIN["main.py"] --> APP["app/workflow.py"]
    APP --> LOG["app/logging.py"]
    APP --> SETTINGS["domain/settings.py"]
    APP --> CAL["domain/calibration.py"]
    APP --> MODELS["domain/models.py"]
    APP --> OFF["domain/offside.py"]
    APP --> STORAGE["io/storage.py"]
    APP --> VIDEO["io/video.py"]
    APP --> PIPE["services/offside_pipeline.py"]
    APP --> UI1["ui/pitch_calibration.py"]
    APP --> UI2["ui/team_labeling.py"]
    APP --> RENDER["rendering/visualization.py"]
    PIPE --> POSE["services/pose_estimator.py"]
    PIPE --> CAL
    PIPE --> PROJ["domain/projection.py"]
    PIPE --> MODELS
    STORAGE --> PATHS["io/paths.py"]
    STORAGE --> MODELS
    UI1 --> SETTINGS
    UI1 --> MODELS
    UI1 --> STYLE["ui/style.py"]
    UI2 --> SETTINGS
    UI2 --> MODELS
    UI2 --> STYLE
    RENDER --> SETTINGS
    RENDER --> MODELS
    OFF --> SETTINGS
    OFF --> MODELS
```

---

## 8. Artefactos de entrada y salida

### 8.1 Entradas principales

- `data/raw/videos/<VIDEO_FILE>`
- `data/preload/pitch_pairs.json`
- `data/preload/team_labels.json`

### 8.2 Salidas principales

- `data/results/images/annotated_frame.jpg`
- `data/results/images/birds_eye.jpg`
- `data/results/json/player_projection.json`
- `data/results/json/offside_decision.json`

### 8.3 Entradas manuales temporales

- Selección manual de puntos de calibración.
- Asignación manual de jugadores a equipos/roles.

---

## 9. Puntos clave de mantenimiento

### 9.1 Si quieres cambiar de vídeo o instante analizado

Modificar en `src/domain/settings.py`:

- `VIDEO_FILE`
- `TARGET_SEC`
- `VIDEO_FPS`
- `WINDOW_SIZE`

### 9.2 Si quieres cambiar la definición de fuera de juego

Revisar:

- `src/domain/offside.py`
- `src/domain/settings.py`
- `src/services/offside_pipeline.py`

### 9.3 Si quieres automatizar más el flujo

Los puntos manuales actuales están en:

- `src/ui/pitch_calibration.py`
- `src/ui/team_labeling.py`

### 9.4 Si quieres tocar inferencia o rendimiento

Revisar:

- `src/services/pose_estimator.py`
- `src/services/offside_pipeline.py`
- `src/io/video.py`

---

## 10. Resumen ejecutivo

La arquitectura actual está separada en capas claras:

- `app` decide el orden de ejecución,
- `domain` contiene la lógica y los datos,
- `io` lee y persiste,
- `services` ejecuta inferencia y proyección,
- `ui` resuelve la intervención manual,
- `rendering` produce el resultado final.

El corazón conceptual del sistema es este:

1. calibrar cámara y campo,
2. obtener pose 2D/3D,
3. proyectar el cuerpo al césped,
4. localizar al penúltimo defensor,
5. comparar atacantes contra esa línea,
6. renderizar y guardar el resultado.

Esta referencia puede usarse como documentación de arquitectura, guía de onboarding y base para futuras refactorizaciones.
