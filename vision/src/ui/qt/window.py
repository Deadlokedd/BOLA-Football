"""PySide6 editorial wizard for the offside workflow."""

from __future__ import annotations

import os
from dataclasses import dataclass

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt, QThread, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QPainter,
    QPen,
    QPolygonF,
    QShortcut,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ...app.session import CalibrationReview, WorkflowSession
from ...domain.calibration import calculate_homography
from ...domain import settings
from ...domain.models import PitchPair, PlayerProjection
from ...rendering.debug_visualization import (
    _COLOR_ATTACKER_DEBUG as _TEAM_CLUSTER_ATTACKER_COLOR,
    _COLOR_BADGE_BG as _TEAM_CLUSTER_BADGE_BG,
    _COLOR_BADGE_ICON as _TEAM_CLUSTER_BADGE_ICON,
    _COLOR_DEFENDER_DEBUG as _TEAM_CLUSTER_DEFENDER_COLOR,
    _ROLE_BADGE_GAP as _TEAM_CLUSTER_ROLE_BADGE_GAP,
    _ROLE_BADGE_SIZE as _TEAM_CLUSTER_ROLE_BADGE_SIZE,
    _draw_shield_icon as _draw_team_cluster_shield_icon,
    _draw_sword_icon as _draw_team_cluster_sword_icon,
)
from ...services.team_color_classifier import UniformClusterResult
from ..pitch_calibration import (
    draw_reference_pitch,
    nearest_pitch_reference_point,
    pitch_reference_positions,
)
from ..player_geometry import bbox_to_ints, find_player_at_point
from ..style import (
    COLOR_BLUE,
    COLOR_BLUE_SOFT,
    COLOR_MUTED,
    COLOR_RED,
    COLOR_RED_SOFT,
    METRICS,
    PALETTE,
    TYPOGRAPHY,
    qt_stylesheet,
    resolve_font_path,
)
from .widgets import (
    CalibrationQualityBar,
    configure_square_tool_button,
    draw_overlay_action_button,
    FunctionWorker,
    ImageGraphicsView,
    IndeterminateProgressBar,
    InteractiveButton,
    numpy_to_qpixmap,
    StepperWidget,
    qcolor_from_bgr,
    set_button_variant,
)


_ROLE_ORDER = ("goalkeeper", "referee")
_ROLE_LABELS = {
    "goalkeeper": "Portero",
    "referee": "Árbitro",
}
_ROLE_BUTTON_LABELS = {
    "goalkeeper": "GK",
    "referee": "R",
}
_ROLE_COLORS = {
    "goalkeeper": QColor(126, 255, 74),
    "referee": QColor(255, 105, 205),
}
_TEAM_CLUSTER_COLORS = (
    QColor(222, 171, 38),
    QColor(154, 72, 255),
)
_LABELING_STATUS_COLUMN_MIN_WIDTHS = (170, 132)
_LABELING_STATUS_COLUMN_PADDING = (36, 30)
_OTHER_COLOR = qcolor_from_bgr(PALETTE.border)
_UNSELECTED_COLOR = qcolor_from_bgr(PALETTE.text_muted)
_PLAYER_HIGHLIGHT_COLOR = QColor(255, 255, 255)
_CALIBRATION_CLICK_COLOR = QColor(255, 247, 0)
_CALIBRATION_THEORETICAL_COLOR = qcolor_from_bgr(COLOR_BLUE)
_CALIBRATION_FIELD_COLOR = QColor(255, 36, 54)
_CALIBRATION_ERROR_COLOR = qcolor_from_bgr(PALETTE.text_muted)


@dataclass(frozen=True)
class WizardStep:
    name: str


@dataclass(frozen=True)
class CalibrationHistoryAction:
    kind: str
    before: PitchPair | None = None
    after: PitchPair | None = None
    index: int | None = None


@dataclass(frozen=True)
class LabelingHistorySnapshot:
    phase: str
    special_roles: dict[str, int | None]
    resolved_roles: set[str]
    cluster_result: UniformClusterResult | None
    attacking_cluster_id: int | None
    active_role: str | None
    selected_player_index: int | None
    pending_role: str | None
    pending_player_index: int | None


def _cluster_qcolor(cluster_id: int, attacking_cluster_id: int | None) -> QColor:
    if attacking_cluster_id is None:
        return QColor(_TEAM_CLUSTER_COLORS[int(cluster_id) % len(_TEAM_CLUSTER_COLORS)])
    if int(cluster_id) == int(attacking_cluster_id):
        return qcolor_from_bgr(_TEAM_CLUSTER_ATTACKER_COLOR)
    return qcolor_from_bgr(_TEAM_CLUSTER_DEFENDER_COLOR)


def _cluster_role_icon(cluster_id: int, attacking_cluster_id: int | None) -> str | None:
    if attacking_cluster_id is None:
        return None
    return "attacker" if int(cluster_id) == int(attacking_cluster_id) else "defender"


def _cluster_fill_alpha(cluster_id: int, attacking_cluster_id: int | None) -> int:
    if attacking_cluster_id is None:
        return 45
    return 58 if int(cluster_id) == int(attacking_cluster_id) else 48


def _draw_role_badge_qt(
    painter: QPainter,
    box: tuple[int, int, int, int],
    role: str | None,
    accent_color: QColor,
    *,
    image_size: tuple[int, int],
) -> None:
    if role is None:
        return

    x0, y0, x1, y1 = box
    image_width, image_height = image_size
    badge_size = _TEAM_CLUSTER_ROLE_BADGE_SIZE
    candidates = (
        (x1 - badge_size, y1 + _TEAM_CLUSTER_ROLE_BADGE_GAP),
        (x0, y1 + _TEAM_CLUSTER_ROLE_BADGE_GAP),
    )
    left = max(0, min(x1 - badge_size, image_width - badge_size - 1))
    top = max(0, min(y1 + _TEAM_CLUSTER_ROLE_BADGE_GAP, image_height - badge_size - 1))
    for candidate_left, candidate_top in candidates:
        if (
            0 <= candidate_left
            and candidate_left + badge_size <= image_width
            and 0 <= candidate_top
            and candidate_top + badge_size <= image_height
        ):
            left, top = candidate_left, candidate_top
            break

    accent_bgr = (accent_color.blue(), accent_color.green(), accent_color.red())
    badge = np.zeros((badge_size, badge_size, 3), dtype=np.uint8)
    cv2.rectangle(
        badge,
        (0, 0),
        (badge_size - 1, badge_size - 1),
        _TEAM_CLUSTER_BADGE_BG,
        -1,
    )
    cv2.rectangle(
        badge,
        (0, 0),
        (badge_size - 1, badge_size - 1),
        accent_bgr,
        1,
        cv2.LINE_AA,
    )
    center = (badge_size // 2, badge_size // 2)
    if role == "attacker":
        _draw_team_cluster_sword_icon(
            badge,
            center,
            size=10,
            color=_TEAM_CLUSTER_BADGE_ICON,
            outline=accent_bgr,
        )
    elif role == "defender":
        _draw_team_cluster_shield_icon(
            badge,
            center,
            size=10,
            color=_TEAM_CLUSTER_BADGE_ICON,
            outline=accent_bgr,
        )
    painter.drawPixmap(left, top, numpy_to_qpixmap(badge))


def _display_data_path(path_value: str | os.PathLike[str] | None) -> str:
    if not path_value:
        return "No disponibles"
    normalized = os.fspath(path_value).replace("\\", "/")
    data_index = normalized.find("/data/")
    if data_index >= 0:
        return normalized[data_index:]
    relative_index = normalized.find("data/")
    if relative_index >= 0:
        return f"/{normalized[relative_index:]}"
    return normalized


def _label_qcolor(label: str | None) -> QColor:
    if label == settings.ATTACKING_TEAM_LABEL:
        return qcolor_from_bgr(COLOR_RED)
    if label == settings.DEFENDING_TEAM_LABEL:
        return qcolor_from_bgr(COLOR_BLUE)
    if label == settings.REFEREE_LABEL:
        return _ROLE_COLORS["referee"]
    return _OTHER_COLOR


def _bbox_to_ints(player: PlayerProjection) -> tuple[int, int, int, int]:
    return bbox_to_ints(player.bbox)


def _find_player_at_point(
    players: list[PlayerProjection],
    x_value: float,
    y_value: float,
) -> int | None:
    return find_player_at_point(players, x_value, y_value)


def _pitch_reference_positions() -> dict[int, tuple[int, int]]:
    return pitch_reference_positions()


def _nearest_pitch_reference_point(x_value: float, y_value: float) -> int | None:
    return nearest_pitch_reference_point(x_value, y_value)


def _clone_pitch_pairs(pitch_pairs: list[PitchPair] | None) -> list[PitchPair]:
    return [
        PitchPair(
            point_id=pair.point_id,
            image_point=(float(pair.image_point[0]), float(pair.image_point[1])),
            pitch_point=(float(pair.pitch_point[0]), float(pair.pitch_point[1])),
        )
        for pair in pitch_pairs or []
    ]


def _clone_pitch_pair(pair: PitchPair) -> PitchPair:
    return PitchPair(
        point_id=pair.point_id,
        image_point=(float(pair.image_point[0]), float(pair.image_point[1])),
        pitch_point=(float(pair.pitch_point[0]), float(pair.pitch_point[1])),
    )


def _project_pitch_point_to_image(
    inverse_homography: np.ndarray,
    pitch_point: tuple[float, float],
) -> tuple[float, float] | None:
    point = np.array([pitch_point[0], pitch_point[1], 1.0], dtype=np.float64)
    pixel = inverse_homography @ point
    if abs(float(pixel[2])) < 1e-9:
        return None
    pixel = pixel[:2] / pixel[2]
    if not np.all(np.isfinite(pixel)):
        return None
    if float(np.max(np.abs(pixel))) > 1_000_000.0:
        return None
    return float(pixel[0]), float(pixel[1])


def _sample_pitch_segment(
    start: tuple[float, float],
    end: tuple[float, float],
    samples: int = 80,
) -> list[tuple[float, float]]:
    xs = np.linspace(start[0], end[0], samples)
    ys = np.linspace(start[1], end[1], samples)
    return [(float(x_value), float(y_value)) for x_value, y_value in zip(xs, ys, strict=False)]


def _sample_pitch_arc(
    center: tuple[float, float],
    radius: float,
    start_angle: float,
    end_angle: float,
    *,
    samples: int = 96,
) -> list[tuple[float, float]]:
    angles = np.linspace(start_angle, end_angle, samples)
    center_x, center_y = center
    return [
        (
            float(center_x + radius * np.cos(angle)),
            float(center_y + radius * np.sin(angle)),
        )
        for angle in angles
    ]


def _official_pitch_line_segments(
) -> tuple[tuple[tuple[float, float], tuple[float, float]], ...]:
    penalty_y = settings.penalty_area_y0()
    goal_y = settings.goal_area_y0()
    center_x = settings.field_center_x()
    length = settings.FIELD_LENGTH
    width = settings.FIELD_WIDTH

    left_penalty_x = settings.PENALTY_AREA_LENGTH
    right_penalty_x = length - settings.PENALTY_AREA_LENGTH
    left_goal_x = settings.GOAL_AREA_LENGTH
    right_goal_x = length - settings.GOAL_AREA_LENGTH

    return (
        ((0.0, 0.0), (length, 0.0)),
        ((length, 0.0), (length, width)),
        ((length, width), (0.0, width)),
        ((0.0, width), (0.0, 0.0)),
        ((center_x, 0.0), (center_x, width)),
        ((0.0, penalty_y), (left_penalty_x, penalty_y)),
        ((left_penalty_x, penalty_y), (left_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH)),
        (
            (left_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
            (0.0, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        ((0.0, goal_y), (left_goal_x, goal_y)),
        ((left_goal_x, goal_y), (left_goal_x, goal_y + settings.GOAL_AREA_WIDTH)),
        ((left_goal_x, goal_y + settings.GOAL_AREA_WIDTH), (0.0, goal_y + settings.GOAL_AREA_WIDTH)),
        ((length, penalty_y), (right_penalty_x, penalty_y)),
        ((right_penalty_x, penalty_y), (right_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH)),
        (
            (right_penalty_x, penalty_y + settings.PENALTY_AREA_WIDTH),
            (length, penalty_y + settings.PENALTY_AREA_WIDTH),
        ),
        ((length, goal_y), (right_goal_x, goal_y)),
        ((right_goal_x, goal_y), (right_goal_x, goal_y + settings.GOAL_AREA_WIDTH)),
        ((right_goal_x, goal_y + settings.GOAL_AREA_WIDTH), (length, goal_y + settings.GOAL_AREA_WIDTH)),
    )


def _corner_arc_specs() -> tuple[tuple[tuple[float, float], float, float], ...]:
    return (
        ((0.0, 0.0), 0.0, np.pi / 2.0),
        ((0.0, settings.FIELD_WIDTH), -np.pi / 2.0, 0.0),
        ((settings.FIELD_LENGTH, 0.0), np.pi / 2.0, np.pi),
        ((settings.FIELD_LENGTH, settings.FIELD_WIDTH), np.pi, 3.0 * np.pi / 2.0),
    )


def _draw_projected_pitch_run(
    painter: QPainter,
    points: list[tuple[float, float]],
    color: QColor,
    thickness: float,
) -> None:
    if len(points) < 2:
        return
    polygon = QPolygonF([QPointF(x_value, y_value) for x_value, y_value in points])
    painter.save()
    pen = QPen(color)
    pen.setWidthF(thickness)
    pen.setStyle(Qt.PenStyle.DashLine)
    pen.setDashPattern([6.0, 4.0])
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    painter.drawPolyline(polygon)
    painter.restore()


def _draw_projected_pitch_polyline(
    painter: QPainter,
    inverse_homography: np.ndarray,
    pitch_points: list[tuple[float, float]],
    *,
    color: QColor,
    thickness: int,
) -> None:
    run: list[tuple[float, float]] = []
    for pitch_point in pitch_points:
        projected = _project_pitch_point_to_image(inverse_homography, pitch_point)
        if projected is None:
            _draw_projected_pitch_run(painter, run, color, thickness)
            run = []
            continue
        run.append(projected)
    _draw_projected_pitch_run(painter, run, color, thickness)


def _draw_projected_pitch_marker(
    painter: QPainter,
    inverse_homography: np.ndarray,
    pitch_point: tuple[float, float],
) -> None:
    projected = _project_pitch_point_to_image(inverse_homography, pitch_point)
    if projected is None:
        return
    painter.save()
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(_CALIBRATION_FIELD_COLOR)
    painter.drawEllipse(QPointF(projected[0], projected[1]), 3.0, 3.0)
    painter.restore()


def _draw_projected_pitch_lines(
    painter: QPainter,
    inverse_homography: np.ndarray,
) -> None:
    for start, end in _official_pitch_line_segments():
        _draw_projected_pitch_polyline(
            painter,
            inverse_homography,
            _sample_pitch_segment(start, end),
            color=_CALIBRATION_FIELD_COLOR,
            thickness=1.2,
        )

    center = (settings.field_center_x(), settings.field_center_y())
    _draw_projected_pitch_polyline(
        painter,
        inverse_homography,
        _sample_pitch_arc(center, settings.CENTER_CIRCLE_RADIUS, 0.0, 2.0 * np.pi),
        color=_CALIBRATION_FIELD_COLOR,
        thickness=1.2,
    )

    center_y = settings.field_center_y()
    arc_angle = np.deg2rad(settings.penalty_arc_half_angle_deg())
    for spot, start_angle, end_angle in (
        ((settings.PENALTY_SPOT_DISTANCE, center_y), -arc_angle, arc_angle),
        (
            (settings.FIELD_LENGTH - settings.PENALTY_SPOT_DISTANCE, center_y),
            np.pi - arc_angle,
            np.pi + arc_angle,
        ),
    ):
        _draw_projected_pitch_polyline(
            painter,
            inverse_homography,
            _sample_pitch_arc(
                spot,
                settings.CENTER_CIRCLE_RADIUS,
                start_angle,
                end_angle,
                samples=48,
            ),
            color=_CALIBRATION_FIELD_COLOR,
            thickness=1.2,
        )
        _draw_projected_pitch_marker(painter, inverse_homography, spot)

    _draw_projected_pitch_marker(painter, inverse_homography, center)

    for center, start_angle, end_angle in _corner_arc_specs():
        _draw_projected_pitch_polyline(
            painter,
            inverse_homography,
            _sample_pitch_arc(center, 1.0, start_angle, end_angle, samples=16),
            color=_CALIBRATION_FIELD_COLOR,
            thickness=1.0,
        )


class WorkflowPage(QWidget):
    """Base class for wizard pages with a main canvas and a contextual rail."""

    stateChanged = Signal()

    def __init__(
        self,
        session: WorkflowSession,
        *,
        title: str,
        subtitle: str,
    ) -> None:
        super().__init__()
        self.session = session
        self.title = title
        self.subtitle = subtitle

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.main_card = QFrame()
        self.main_card.setObjectName("surfaceCard")
        self.main_card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.main_layout = QVBoxLayout(self.main_card)
        self.main_layout.setContentsMargins(14, 14, 14, 14)
        self.main_layout.setSpacing(10)

        self.sidebar_card = QFrame()
        self.sidebar_card.setObjectName("sidebarCard")
        self.sidebar_card.setMinimumWidth(max(240, METRICS.sidebar_width - 44))
        self.sidebar_card.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        self.sidebar_layout = QVBoxLayout(self.sidebar_card)
        self.sidebar_layout.setContentsMargins(14, 14, 14, 14)
        self.sidebar_layout.setSpacing(10)

        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar_scroll.setWidget(self.sidebar_card)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(0)
        self.splitter.addWidget(self.main_card)
        self.splitter.addWidget(self.sidebar_scroll)
        self.splitter.setStretchFactor(0, 5)
        self.splitter.setStretchFactor(1, 2)
        self.splitter.setSizes([1100, METRICS.sidebar_width])

        root.addWidget(self.splitter, 1)

    def on_enter(self) -> None:
        pass

    def on_next(self) -> bool:
        return True

    def can_continue(self) -> bool:
        return True

    def next_label(self) -> str:
        return "Continuar"

    def back_enabled(self) -> bool:
        return True


class StartPage(WorkflowPage):
    def __init__(self, session: WorkflowSession) -> None:
        super().__init__(
            session,
            title="Inicio",
            subtitle="Revisa el frame de entrada y decide si quieres cargar la calibración guardada o empezar desde cero.",
        )
        self.preview = ImageGraphicsView(pan_enabled=False)
        self.preview.setMinimumHeight(300)
        self.main_layout.addWidget(self.preview, 1)

        self.info_label = QLabel()
        self.info_label.setObjectName("mutedLabel")
        self.info_label.setWordWrap(True)
        self.sidebar_layout.addWidget(self.info_label)

        self.sidebar_layout.addStretch(1)
        self.help_label = QLabel()
        self.help_label.setObjectName("mutedLabel")
        self.help_label.setWordWrap(True)
        self.sidebar_layout.addWidget(self.help_label)

    def on_enter(self) -> None:
        self.preview.set_image(self.session.reference_frame)
        intrinsics_text = _display_data_path(self.session.intrinsics_source)
        storage = getattr(self.session, "storage", None)
        homography_path = getattr(storage, "pitch_pairs_path", None)
        has_cached_json = bool(self.session.cached_pitch_pairs)
        info_chunks = [
            f"<b>Vídeo</b><br>{self.session.video_file}",
            f"<b>Instante analizado</b><br>{self.session.target_sec:.1f}s",
            f"<b>Parámetros de cámara</b><br>{intrinsics_text}",
        ]
        if has_cached_json:
            info_chunks.append(f"<b>JSON homografía</b><br>{_display_data_path(homography_path)}")
        self.info_label.setTextFormat(Qt.TextFormat.RichText)
        self.info_label.setText("<br><br>".join(info_chunks))
        if has_cached_json:
            self.help_label.show()
        else:
            self.session.calibration_source = "fresh"
            self.help_label.clear()
            self.help_label.hide()
        self.stateChanged.emit()

    def _select_cached(self) -> None:
        self.session.calibration_source = "cached"
        self.stateChanged.emit()

    def _select_fresh(self) -> None:
        self.session.calibration_source = "fresh"
        self.stateChanged.emit()

    def back_enabled(self) -> bool:
        return False

    def can_continue(self) -> bool:
        return False


class CalibrationPage(WorkflowPage):
    def __init__(self, session: WorkflowSession) -> None:
        super().__init__(
            session,
            title="Calibración",
            subtitle="Selecciona un punto del mapa, colócalo en el frame y ajusta la homografía hasta que el error y las líneas del campo queden coherentes.",
        )
        self._applied_source: str | None = None
        self.selections: list[PitchPair] = []
        self.current_point_id: int | None = None
        self.pending_image_point: tuple[float, float] | None = None
        self.review: CalibrationReview | None = None
        self.review_error: str | None = None
        self.dragging_selection_index: int | None = None
        self.drag_start_pair: PitchPair | None = None
        self.selected_selection_index: int | None = None
        self.hovered_selection_index: int | None = None
        self.hovered_pitch_point_id: int | None = None
        self.tool_mode = "move"
        self.drag_happened = False
        self.ignore_next_click = False
        self.pending_action_rects: dict[str, tuple[float, float, float, float]] = {}
        self.history: list[CalibrationHistoryAction] = []

        self.image_view = ImageGraphicsView(pan_enabled=False)
        self.image_view.setMinimumHeight(360)
        self.image_view.imageClicked.connect(self._on_image_clicked)
        self.image_view.imagePressed.connect(self._on_image_pressed)
        self.image_view.imageMoved.connect(self._on_image_moved)
        self.image_view.imageReleased.connect(self._on_image_released)
        self.image_view.imageHovered.connect(self._on_image_hovered)
        self.image_view.imageHoverLeft.connect(self._on_image_hover_left)
        self.image_view.set_cursor_resolver(self._image_cursor_shape)
        self.image_view.set_overlay_renderer(self._draw_image_overlay)
        self.main_layout.addWidget(self.image_view, 1)

        self.pitch_view = ImageGraphicsView(zoom_enabled=False, pan_enabled=False)
        self.pitch_view.setFixedHeight(270)
        self.pitch_view.imageClicked.connect(self._on_pitch_clicked)
        self.pitch_view.imageHovered.connect(self._on_pitch_hovered)
        self.pitch_view.imageHoverLeft.connect(self._on_pitch_hover_left)
        self.pitch_view.set_cursor_resolver(self._pitch_cursor_shape)
        self.sidebar_layout.addWidget(self.pitch_view)

        add_row = QWidget()
        add_layout = QHBoxLayout(add_row)
        add_layout.setContentsMargins(0, 0, 0, 0)
        add_layout.setSpacing(6)
        self.add_point_button = InteractiveButton("+")
        configure_square_tool_button(self.add_point_button, point_size=12.8)
        self.undo_button = InteractiveButton("↶")
        configure_square_tool_button(self.undo_button, point_size=6)
        self.delete_button = InteractiveButton("🗑")
        self.delete_button.setToolTip("Eliminar punto seleccionado")
        configure_square_tool_button(self.delete_button, point_size=12.1)
        add_layout.addWidget(self.add_point_button)
        add_layout.addWidget(self.undo_button)
        add_layout.addWidget(self.delete_button)
        add_layout.addStretch(1)
        self.sidebar_layout.addWidget(add_row)

        self.guide_label = QLabel()
        self.guide_label.setWordWrap(True)
        self.guide_label.setTextFormat(Qt.TextFormat.RichText)
        self.guide_label.setText(
            "<b>Guía de uso</b><br>"
            "• Arrastra los puntos de la imagen para refinar la calibración.<br>"
            "• Usa + para añadir nuevos puntos.<br>"
            "• Usa ↶ para deshacer cambios.<br>"
            "• Usa 🗑 para eliminar el punto seleccionado."
        )
        self.sidebar_layout.addWidget(self.guide_label)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.status_label.hide()
        self.sidebar_layout.addWidget(self.status_label)
        self.sidebar_layout.addStretch(1)

        self.quality_section = QWidget()
        quality_layout = QVBoxLayout(self.quality_section)
        quality_layout.setContentsMargins(0, 0, 0, 0)
        quality_layout.setSpacing(0)

        quality_header = QWidget()
        quality_header_layout = QHBoxLayout(quality_header)
        quality_header_layout.setContentsMargins(0, 0, 0, 0)
        quality_header_layout.setSpacing(8)
        self.metrics_label = QLabel()
        self.metrics_label.setWordWrap(True)
        self.metrics_label.setTextFormat(Qt.TextFormat.RichText)
        quality_header_layout.addWidget(self.metrics_label, 0, Qt.AlignmentFlag.AlignVCenter)
        self.quality_bar = CalibrationQualityBar()
        self.quality_bar.hide()
        quality_header_layout.addWidget(self.quality_bar, 0, Qt.AlignmentFlag.AlignVCenter)
        quality_header_layout.addStretch(1)
        quality_layout.addWidget(quality_header)

        quality_hint_row = QWidget()
        quality_hint_layout = QHBoxLayout(quality_hint_row)
        quality_hint_layout.setContentsMargins(0, 0, 0, 0)
        quality_hint_layout.setSpacing(0)
        self.quality_hint_label = QLabel()
        self.quality_hint_label.setWordWrap(False)
        self.quality_hint_label.setTextFormat(Qt.TextFormat.PlainText)
        self.quality_hint_label.setMinimumWidth(320)
        self.quality_hint_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.quality_hint_label.setStyleSheet(
            f"font-size: {TYPOGRAPHY.small_px}px; font-style: italic;"
        )
        self.quality_hint_label.hide()
        quality_hint_layout.addWidget(self.quality_hint_label, 0, Qt.AlignmentFlag.AlignLeft)
        quality_hint_layout.addStretch(1)
        quality_layout.addWidget(quality_hint_row)
        self.sidebar_layout.addWidget(self.quality_section)

        self.add_point_button.clicked.connect(self._toggle_create_mode)
        self.undo_button.clicked.connect(self._undo_last_action)
        self.delete_button.clicked.connect(self._delete_selected_from_toolbar)
        QShortcut("Delete", self, activated=self._delete_active_point)
        QShortcut("Backspace", self, activated=self._delete_active_point)
        QShortcut("Return", self, activated=self._confirm_pending_point)
        QShortcut("Enter", self, activated=self._confirm_pending_point)
        self._install_create_mode_dismiss_filters()

    def _install_create_mode_dismiss_filters(self) -> None:
        self.installEventFilter(self)
        for widget in self.findChildren(QWidget):
            widget.installEventFilter(self)

    def _widget_is_within(self, watched: QWidget, ancestor: QWidget) -> bool:
        current: QWidget | None = watched
        while current is not None:
            if current is ancestor:
                return True
            current = current.parentWidget()
        return False

    def _event_hits_widget(self, event, widget: QWidget) -> bool:
        if not hasattr(event, "globalPosition"):
            return False
        global_pos = event.globalPosition().toPoint()
        return widget.rect().contains(widget.mapFromGlobal(global_pos))

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if (
            self.tool_mode == "create"
            and event.type() == QEvent.Type.MouseButtonPress
            and isinstance(watched, QWidget)
        ):
            should_keep_create_mode = any(
                self._event_hits_widget(event, allowed_widget)
                for allowed_widget in (
                    self.image_view.viewport(),
                    self.pitch_view.viewport(),
                    self.add_point_button,
                )
            )
            if not should_keep_create_mode:
                should_keep_create_mode = any(
                    self._widget_is_within(watched, allowed_widget)
                    for allowed_widget in (self.image_view, self.pitch_view, self.add_point_button)
                )
            if not should_keep_create_mode:
                self._set_tool_mode("move")
        return super().eventFilter(watched, event)

    def on_enter(self) -> None:
        self._apply_session_choice()
        self.image_view.set_image(self.session.reference_frame)
        self._refresh_reference()
        self._refresh_sidebar()
        self.stateChanged.emit()

    def _apply_session_choice(self) -> None:
        source = getattr(self.session, "calibration_source", "fresh")
        if source not in {"cached", "fresh"}:
            source = "fresh"
        if source == self._applied_source:
            return
        self._applied_source = source
        self.current_point_id = None
        self.pending_image_point = None
        self.dragging_selection_index = None
        self.drag_start_pair = None
        self.selected_selection_index = None
        self.hovered_selection_index = None
        self.hovered_pitch_point_id = None
        self.tool_mode = "move"
        self.drag_happened = False
        self.ignore_next_click = False
        self.pending_action_rects = {}
        self.history = []
        self.review = None
        self.review_error = None
        self.selections = (
            _clone_pitch_pairs(self.session.cached_pitch_pairs)
            if source == "cached" and bool(self.session.cached_pitch_pairs)
            else []
        )
        self._recompute_review()

    def _set_tool_mode(self, tool_mode: str) -> None:
        if tool_mode not in {"create", "move"}:
            return
        if tool_mode == self.tool_mode and (tool_mode != "create" or self.current_point_id is None):
            return
        self.tool_mode = tool_mode
        if tool_mode == "create":
            self.selected_selection_index = None
            self.current_point_id = None
            self.pending_image_point = None
        else:
            self.current_point_id = None
            self.pending_image_point = None
            self.hovered_pitch_point_id = None
        self._refresh_reference()
        self._refresh_sidebar()
        self.stateChanged.emit()

    def _toggle_create_mode(self) -> None:
        if self.tool_mode == "create":
            self._set_tool_mode("move")
            return
        self._set_tool_mode("create")

    def _activate_create_mode(self) -> None:
        self._set_tool_mode("create")

    def _recompute_review(self) -> None:
        self.review_error = None
        if len(self.selections) < 4:
            self.review = None
            return
        try:
            self.review = self.session.build_calibration_review(self.selections)
        except RuntimeError as exc:
            self.review = None
            self.review_error = str(exc)

    def _current_homography(self) -> np.ndarray | None:
        if self.review is None or len(self.selections) < 4:
            return None
        image_points = np.array([pair.image_point for pair in self.selections], dtype=np.float32)
        pitch_points = np.array([pair.pitch_point for pair in self.selections], dtype=np.float32)
        try:
            return calculate_homography(image_points, pitch_points)
        except RuntimeError:
            return None

    def _selection_index_for_point_id(self, point_id: int) -> int | None:
        for index, selection in enumerate(self.selections):
            if selection.point_id == point_id:
                return index
        return None

    def _push_history(
        self,
        *,
        kind: str,
        before: PitchPair | None = None,
        after: PitchPair | None = None,
        index: int | None = None,
    ) -> None:
        self.history.append(
            CalibrationHistoryAction(
                kind=kind,
                before=_clone_pitch_pair(before) if before is not None else None,
                after=_clone_pitch_pair(after) if after is not None else None,
                index=index,
            )
        )

    def _sync_calibration_ui(self, *, recompute_review: bool = False) -> None:
        if recompute_review:
            self._recompute_review()
        self._refresh_reference()
        self._refresh_sidebar()
        self.stateChanged.emit()

    def _selection_index_at(self, x_value: float, y_value: float, *, radius: float = 16.0) -> int | None:
        best_index = None
        best_distance = radius
        for index, pair in enumerate(self.selections):
            distance = float(np.hypot(pair.image_point[0] - x_value, pair.image_point[1] - y_value))
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _pitch_selection_index_at(self, x_value: float, y_value: float, *, radius: float = 16.0) -> int | None:
        best_index = None
        best_distance = radius
        for index, selection in enumerate(self.selections):
            pitch_x, pitch_y = _pitch_reference_positions()[selection.point_id]
            distance = float(np.hypot(pitch_x - x_value, pitch_y - y_value))
            if distance <= best_distance:
                best_distance = distance
                best_index = index
        return best_index

    def _pending_action_at(self, x_value: float, y_value: float) -> str | None:
        for action_name, rect in self.pending_action_rects.items():
            left, top, width, height = rect
            if left <= x_value <= left + width and top <= y_value <= top + height:
                return action_name
        return None

    def _pitch_point_id_at(self, x_value: float, y_value: float) -> int | None:
        point_id = _nearest_pitch_reference_point(x_value, y_value)
        if point_id is None:
            return None
        if point_id != self.current_point_id and any(
            selection.point_id == point_id for selection in self.selections
        ):
            return None
        return point_id

    def _refresh_reference(self) -> None:
        self.pitch_view.set_image(
            draw_reference_pitch(
                selections=self.selections,
                current_click_id=self.current_point_id,
                selected_point_id=(
                    self.selections[self.selected_selection_index].point_id
                    if self.selected_selection_index is not None
                    else None
                ),
                hovered_point_id=self.hovered_pitch_point_id if self.tool_mode == "create" else None,
            )
        )
        self.pitch_view.viewport().update()
        self.image_view.viewport().update()

    def _point_badge_html(self, point_id: int) -> str:
        border = qcolor_from_bgr(PALETTE.accent_blue).name()
        fill = qcolor_from_bgr(COLOR_BLUE_SOFT).name()
        text = qcolor_from_bgr(PALETTE.accent_blue).name()
        return (
            f"<span style='display:inline-block; border:1px solid {border}; "
            f"background:{fill}; color:{text}; padding:2px 7px; font-weight:700;'>"
            f"P{point_id:02d}</span>"
        )

    def _refresh_sidebar(self) -> None:
        set_button_variant(self.add_point_button, "accent-green" if self.tool_mode == "create" else "soft-green")
        set_button_variant(self.undo_button, "accent-blue")
        self.undo_button.setEnabled(bool(self.history))
        set_button_variant(self.delete_button, "soft-red")
        self.delete_button.setVisible(self.selected_selection_index is not None)
        self.delete_button.setEnabled(self.selected_selection_index is not None)

        if self.tool_mode == "create" and self.current_point_id is None and self.pending_image_point is None:
            self.status_label.setText(
                "<b>Crear punto</b><br>Selecciona un punto del campo 2D y después haz click "
                "en el lugar de la imagen de la izquierda donde se encuentra el punto."
            )
            self.status_label.show()
        elif self.tool_mode == "create" and self.current_point_id is not None and self.pending_image_point is None:
            pitch_point = settings.PITCH_REFERENCE_POINTS[self.current_point_id]
            point_badge = self._point_badge_html(self.current_point_id)
            self.status_label.setText(
                f"<b>Punto activo</b><br>{point_badge}<br>"
                "Haz click en el lugar de la imagen de la izquierda donde se encuentra el punto."
            )
            self.status_label.show()
        elif self.pending_image_point is not None and self.current_point_id is not None:
            point_badge = self._point_badge_html(self.current_point_id)
            self.status_label.setText(
                f"<b>Punto pendiente</b><br>{point_badge}<br>"
            )
            self.status_label.show()
        elif self.selected_selection_index is not None:
            selection = self.selections[self.selected_selection_index]
            point_badge = self._point_badge_html(selection.point_id)
            self.status_label.setText(
                f"<b>Punto seleccionado</b><br>{point_badge}<br>"
            )
            self.status_label.show()
        else:
            self.status_label.clear()
            self.status_label.hide()

        detail_sections: list[str] = []
        if self.review_error is not None:
            self.quality_bar.hide()
            self.quality_bar.set_error(None)
            self.quality_hint_label.hide()
            self.quality_hint_label.clear()
            detail_sections.append(f"<b>Homografía</b><br>No se pudo calcular.<br>{self.review_error}")
        elif self.review is not None:
            self.quality_bar.set_error(self.review.mean_error_px)
            self.quality_bar.show()
            can_accept = self.review.mean_error_px < 10.0
            if self.review.mean_error_px < 5.0:
                quality_hint = "Listo para continuar."
                hint_color = qcolor_from_bgr(PALETTE.accent_green).name()
            elif self.review.mean_error_px < 10.0:
                quality_hint = "Se recomienda reducir el error antes de continuar."
                hint_color = qcolor_from_bgr(PALETTE.accent_warning).name()
            else:
                quality_hint = "Ajusta los puntos hasta bajar de 10 px para continuar."
                hint_color = qcolor_from_bgr(PALETTE.accent_red).name()
            self.quality_hint_label.setStyleSheet(
                f"font-size: {TYPOGRAPHY.small_px}px; font-style: italic; color: {hint_color};"
                "padding-top: 0px; margin-top: 0px;"
            )
            self.quality_hint_label.setText(quality_hint)
            self.quality_hint_label.show()
            detail_sections.append("<b>Error</b>")
        else:
            self.quality_bar.hide()
            self.quality_bar.set_error(None)
            self.quality_hint_label.hide()
            self.quality_hint_label.clear()
            detail_sections.append(
                f"<b>Homografía</b><br>Se calcula al confirmar 4 puntos. "
                f"Confirmados: {len(self.selections)}/4"
            )

        self.metrics_label.setText("<br><br>".join(detail_sections))

    def _delete_selected_from_toolbar(self) -> None:
        if self.selected_selection_index is None:
            return
        self._delete_selection(self.selected_selection_index)

    def _pitch_cursor_shape(self, x_value: float, y_value: float) -> Qt.CursorShape | None:
        if self.tool_mode != "create":
            return None
        return (
            Qt.CursorShape.PointingHandCursor
            if self._pitch_point_id_at(x_value, y_value) is not None
            else None
        )

    def _image_cursor_shape(self, x_value: float, y_value: float) -> Qt.CursorShape | None:
        if self._pending_action_at(x_value, y_value) is not None:
            return Qt.CursorShape.PointingHandCursor
        return (
            Qt.CursorShape.PointingHandCursor
            if self._selection_index_at(x_value, y_value) is not None
            else None
        )

    def _on_pitch_hovered(self, x_value: float, y_value: float) -> None:
        hovered_point_id = self._pitch_point_id_at(x_value, y_value) if self.tool_mode == "create" else None
        if hovered_point_id == self.hovered_pitch_point_id:
            return
        self.hovered_pitch_point_id = hovered_point_id
        self._refresh_reference()

    def _on_pitch_hover_left(self) -> None:
        if self.hovered_pitch_point_id is None:
            return
        self.hovered_pitch_point_id = None
        self._refresh_reference()

    def _on_image_hovered(self, x_value: float, y_value: float) -> None:
        hovered_selection_index = self._selection_index_at(x_value, y_value)
        if hovered_selection_index == self.hovered_selection_index:
            return
        self.hovered_selection_index = hovered_selection_index
        self.image_view.viewport().update()

    def _on_image_hover_left(self) -> None:
        if self.hovered_selection_index is None:
            return
        self.hovered_selection_index = None
        self.image_view.viewport().update()

    def _delete_selection(self, selection_index: int) -> None:
        if not (0 <= selection_index < len(self.selections)):
            return
        deleted_pair = _clone_pitch_pair(self.selections[selection_index])
        self.selections.pop(selection_index)
        self.selected_selection_index = None
        self._push_history(kind="delete", before=deleted_pair, index=selection_index)
        self._sync_calibration_ui(recompute_review=True)

    def _confirm_pending_point(self) -> None:
        if self.pending_image_point is None or self.current_point_id is None:
            return
        created_pair = PitchPair(
            point_id=self.current_point_id,
            image_point=(float(self.pending_image_point[0]), float(self.pending_image_point[1])),
            pitch_point=settings.PITCH_REFERENCE_POINTS[self.current_point_id],
        )
        insert_index = len(self.selections)
        self.selections.append(created_pair)
        self.selected_selection_index = insert_index
        self._push_history(kind="create", after=created_pair, index=insert_index)
        self.pending_image_point = None
        self.current_point_id = None
        self.tool_mode = "create"
        self._sync_calibration_ui(recompute_review=True)

    def _discard_pending_point(self) -> None:
        if self.pending_image_point is None:
            return
        self.pending_image_point = None
        self._sync_calibration_ui()

    def _on_pitch_clicked(self, x_value: float, y_value: float) -> None:
        if self.tool_mode != "create":
            return
        point_id = self._pitch_point_id_at(x_value, y_value)
        if point_id is None:
            return
        self.current_point_id = point_id
        self.selected_selection_index = None
        self.pending_image_point = None
        self._sync_calibration_ui()

    def _on_pitch_pressed(self, x_value: float, y_value: float) -> None:
        del x_value, y_value

    def _on_pitch_moved(self, x_value: float, y_value: float) -> None:
        del x_value, y_value

    def _on_pitch_released(self, x_value: float, y_value: float) -> None:
        del x_value, y_value

    def _delete_active_point(self) -> None:
        if self.pending_image_point is not None:
            self._discard_pending_point()
            return
        if self.selected_selection_index is not None:
            self._delete_selection(self.selected_selection_index)
            return
        if self.current_point_id is not None:
            self.current_point_id = None
            self.pending_image_point = None
            self._sync_calibration_ui()

    def _on_image_pressed(self, x_value: float, y_value: float) -> None:
        if self.tool_mode != "move":
            return
        selection_index = self._selection_index_at(x_value, y_value)
        if selection_index is None:
            if self.selected_selection_index is not None:
                self.selected_selection_index = None
                self._sync_calibration_ui()
            return
        self.dragging_selection_index = selection_index
        self.drag_start_pair = _clone_pitch_pair(self.selections[selection_index])
        self.selected_selection_index = selection_index
        self.drag_happened = False
        self._sync_calibration_ui()

    def _on_image_moved(self, x_value: float, y_value: float) -> None:
        if self.dragging_selection_index is None:
            return
        dragged_pair = self.selections[self.dragging_selection_index]
        dragged_pair.image_point = (float(x_value), float(y_value))
        self.selected_selection_index = self.dragging_selection_index
        self.drag_happened = True
        self._sync_calibration_ui(recompute_review=True)

    def _on_image_released(self, _x_value: float, _y_value: float) -> None:
        if self.dragging_selection_index is not None and self.drag_happened:
            self.ignore_next_click = True
            if self.drag_start_pair is not None:
                updated_pair = self.selections[self.dragging_selection_index]
                if updated_pair.image_point != self.drag_start_pair.image_point:
                    self._push_history(
                        kind="update",
                        before=self.drag_start_pair,
                        after=updated_pair,
                        index=self.dragging_selection_index,
                    )
        if self.dragging_selection_index is not None:
            self.selected_selection_index = self.dragging_selection_index
        self.dragging_selection_index = None
        self.drag_start_pair = None
        self.drag_happened = False

    def _on_image_clicked(self, x_value: float, y_value: float) -> None:
        if self.ignore_next_click:
            self.ignore_next_click = False
            return
        pending_action = self._pending_action_at(x_value, y_value)
        if pending_action == "confirm":
            self._confirm_pending_point()
            return
        if pending_action == "cancel":
            self._discard_pending_point()
            return
        if self.tool_mode == "create" and self.current_point_id is not None:
            self.pending_image_point = (float(x_value), float(y_value))
            self.selected_selection_index = None
            self._sync_calibration_ui()
            return
        selection_index = self._selection_index_at(x_value, y_value)
        if selection_index is not None:
            self.selected_selection_index = selection_index
            self._sync_calibration_ui()
            return
        if self.selected_selection_index is not None:
            self.selected_selection_index = None
            self._sync_calibration_ui()

    def _draw_pitch_overlay(self, painter: QPainter) -> None:
        del painter

    def _draw_image_overlay(self, painter: QPainter) -> None:
        self.pending_action_rects = {}
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        point_font = painter.font()
        point_font.setPointSizeF(max(7.0, point_font.pointSizeF() - 2.0))
        homography = self._current_homography()
        if homography is not None:
            try:
                inverse_homography = np.linalg.inv(np.asarray(homography, dtype=np.float64))
                _draw_projected_pitch_lines(painter, inverse_homography)
            except np.linalg.LinAlgError:
                inverse_homography = None
        for index, selection in enumerate(self.selections):
            clicked = selection.image_point
            selected = index == self.selected_selection_index or index == self.dragging_selection_index
            hovered = index == self.hovered_selection_index
            radius = 5.1 if selected else 4.8 if hovered else 4.4
            ring_color = QColor(_CALIBRATION_CLICK_COLOR)
            fill_color = QColor(_CALIBRATION_CLICK_COLOR)
            fill_color.setAlpha(30)
            painter.setPen(QPen(ring_color, 3.7 if selected else 1.9 if hovered else 1.55))
            painter.setBrush(QBrush(fill_color))
            painter.drawEllipse(QPointF(clicked[0], clicked[1]), radius, radius)
            painter.setPen(QPen(ring_color, 1))
            painter.setFont(point_font)
            painter.drawText(int(clicked[0]) + 7, int(clicked[1]) - 7, f"P{selection.point_id:02d}")
            if self.review is not None and selection.point_id in self.review.reprojected_points:
                repro = self.review.reprojected_points[selection.point_id]
                painter.setPen(QPen(_CALIBRATION_ERROR_COLOR, 1))
                painter.drawLine(
                    int(clicked[0]),
                    int(clicked[1]),
                    int(repro[0]),
                    int(repro[1]),
                )
                painter.setPen(QPen(_CALIBRATION_THEORETICAL_COLOR, 2))
                painter.drawLine(int(repro[0]) - 5, int(repro[1]) - 5, int(repro[0]) + 5, int(repro[1]) + 5)
                painter.drawLine(int(repro[0]) - 5, int(repro[1]) + 5, int(repro[0]) + 5, int(repro[1]) - 5)

        if self.pending_image_point is not None:
            pending_x, pending_y = self.pending_image_point
            pending_outline = QColor(_CALIBRATION_CLICK_COLOR)
            pending_fill = QColor(_CALIBRATION_CLICK_COLOR)
            pending_fill.setAlpha(38)
            painter.setPen(QPen(pending_outline, 1.6))
            painter.setBrush(QBrush(pending_fill))
            painter.drawEllipse(QPointF(pending_x, pending_y), 3.8, 3.8)

            icon_size = 14.0
            icon_left = pending_x + 10.0
            confirm_rect = (icon_left, pending_y - icon_size - 1.0, icon_size, icon_size)
            cancel_rect = (icon_left, pending_y + 1.0, icon_size, icon_size)
            self.pending_action_rects = {
                "confirm": confirm_rect,
                "cancel": cancel_rect,
            }
            draw_overlay_action_button(
                painter,
                confirm_rect,
                border_color=qcolor_from_bgr(PALETTE.accent_green),
                icon="check",
                fill_alpha=238,
            )
            draw_overlay_action_button(
                painter,
                cancel_rect,
                border_color=qcolor_from_bgr(COLOR_RED),
                icon="x",
                fill_alpha=238,
            )
        painter.restore()

    def _undo_last_action(self) -> None:
        if not self.history:
            return
        action = self.history.pop()
        self.current_point_id = None
        self.pending_image_point = None

        if action.kind == "create" and action.after is not None:
            selection_index = self._selection_index_for_point_id(action.after.point_id)
            if selection_index is not None:
                self.selections.pop(selection_index)
            self.selected_selection_index = None
        elif action.kind == "delete" and action.before is not None:
            insert_index = min(action.index or len(self.selections), len(self.selections))
            self.selections.insert(insert_index, _clone_pitch_pair(action.before))
            self.selected_selection_index = insert_index
        elif action.kind == "update" and action.before is not None and action.after is not None:
            selection_index = self._selection_index_for_point_id(action.after.point_id)
            if selection_index is None:
                selection_index = self._selection_index_for_point_id(action.before.point_id)
            if selection_index is not None:
                self.selections[selection_index] = _clone_pitch_pair(action.before)
                self.selected_selection_index = selection_index

        self._sync_calibration_ui(recompute_review=True)

    def can_continue(self) -> bool:
        return (
            self.current_point_id is None
            and len(self.selections) >= 4
            and self.review is not None
            and self.review.mean_error_px < 10.0
        )

    def on_next(self) -> bool:
        if len(self.selections) < 4 or self.review is None or self.review.mean_error_px >= 10.0:
            return False
        self.session.set_pitch_pairs(self.selections)
        return True


class ProcessingPage(WorkflowPage):
    def __init__(self, session: WorkflowSession) -> None:
        super().__init__(
            session,
            title="Procesado",
            subtitle="Ejecuta detección, pose y proyección antes del etiquetado.",
        )
        self.ready = False
        self.error_text: str | None = None
        self.thread: QThread | None = None
        self.worker: FunctionWorker | None = None

        self.preview = ImageGraphicsView()
        self.preview.setMinimumHeight(340)
        self.preview.set_overlay_renderer(self._draw_overlay)
        self.main_layout.addWidget(self.preview, 1)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.sidebar_layout.addWidget(self.progress)
        self.summary = QLabel("Preparando procesado…")
        self.summary.setWordWrap(True)
        self.sidebar_layout.addWidget(self.summary)
        self.sidebar_layout.addStretch(1)

    def on_enter(self) -> None:
        self.preview.set_image(self.session.reference_frame)
        if self.ready:
            self.stateChanged.emit()
            return
        if self.thread is None:
            self._start_worker()

    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = FunctionWorker(self.session.ensure_processed)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._on_processed)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _on_processed(self, _result) -> None:
        self.ready = True
        self.progress.setRange(0, 1)
        self.progress.setValue(1)
        players = self.session.frame_result.players if self.session.frame_result else []
        self.summary.setText(f"Jugadores proyectados: {len(players)}")
        self.preview.viewport().update()
        self.worker = None
        self.thread = None
        self.stateChanged.emit()

    def _on_failed(self, error_text: str) -> None:
        self.error_text = error_text
        self.summary.setText("Error durante el procesado.\nConsulta el log para más detalle.")
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        self.worker = None
        self.thread = None
        self.stateChanged.emit()

    def _draw_overlay(self, painter: QPainter) -> None:
        if not self.session.frame_result:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(qcolor_from_bgr(COLOR_BLUE), 2)
        painter.setPen(pen)
        for player in self.session.frame_result.players:
            x0, y0, x1, y1 = _bbox_to_ints(player)
            painter.drawRect(x0, y0, x1 - x0, y1 - y0)
            painter.drawText(x0 + 4, max(18, y0 - 8), f"J{player.index}")
        painter.restore()

    def can_continue(self) -> bool:
        return self.ready and self.error_text is None


class ProcessingTransitionDialog(QDialog):
    """Modal progress dialog shown while frame processing runs between steps."""

    def __init__(self, session: WorkflowSession, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.session = session
        self._result = None
        self._error_text: str | None = None
        self._started = False

        self.setModal(True)
        self.setWindowFlags(
            Qt.WindowType.Dialog
            | Qt.WindowType.CustomizeWindowHint
            | Qt.WindowType.FramelessWindowHint
        )
        self.setMinimumWidth(420)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        card = QFrame()
        card.setObjectName("surfaceCard")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        self.summary = QLabel("Procesando jugadores")
        self.summary.setStyleSheet("font-weight: 700;")
        self.summary.setWordWrap(False)

        self.progress = IndeterminateProgressBar()
        self.progress.setMinimumWidth(220)

        card_layout.addWidget(self.summary)
        card_layout.addWidget(self.progress)
        layout.addWidget(card)

        self.thread = QThread(self)
        self.worker = FunctionWorker(self.session.ensure_processed)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.finished.connect(self.accept)

    def run_and_wait(self) -> tuple[object | None, str | None]:
        if not self._started:
            self._started = True
            self.thread.start()
        self.exec()
        return self._result, self._error_text

    def closeEvent(self, event) -> None:  # noqa: N802
        if self.thread.isRunning():
            event.ignore()
            return
        super().closeEvent(event)

    def _on_worker_finished(self, result: object) -> None:
        self._result = result
        self.progress.set_complete()
        self.summary.setText("Procesando jugadores")

    def _on_worker_failed(self, error_text: str) -> None:
        self._error_text = error_text
        self.progress.set_failed()
        self.summary.setText("No se pudo completar el procesado.")


class LabelingPage(WorkflowPage):
    _GUIDE_HTML = (
        "<b>Guía de uso</b><br>"
        "• Usa <b>GK</b> para asignar el portero defensor.<br>"
        "• Usa <b>R</b> para asignar el árbitro o <b>→</b> para omitirlo.<br>"
        "• Usa <b>A/D</b> para escoger el equipo atacante cuando los roles estén resueltos.<br>"
        "• Usa <b>↶</b> para deshacer y <b>🗑</b> para borrar el rol del jugador seleccionado."
    )

    def __init__(self, session: WorkflowSession) -> None:
        super().__init__(
            session,
            title="Equipos",
            subtitle="Resuelve roles especiales y decide qué cluster corresponde al equipo atacante.",
        )
        self.phase = "roles"
        self.special_roles: dict[str, int | None] = {"goalkeeper": None, "referee": None}
        self.resolved_roles: set[str] = set()
        self.cluster_result: UniformClusterResult | None = None
        self.attacking_cluster_id: int | None = None
        self.active_role: str | None = None
        self.selected_player_index: int | None = None
        self.pending_role: str | None = None
        self.pending_player_index: int | None = None
        self.pending_action_rects: dict[str, tuple[float, float, float, float]] = {}
        self.history: list[LabelingHistorySnapshot] = []

        self.image_view = ImageGraphicsView()
        self.image_view.setMinimumHeight(340)
        self.image_view.imageClicked.connect(self._on_image_clicked)
        self.image_view.set_cursor_resolver(self._image_cursor_shape)
        self.image_view.set_overlay_renderer(self._draw_overlay)
        self.main_layout.addWidget(self.image_view, 1)

        buttons_row = QWidget()
        buttons_layout = QHBoxLayout(buttons_row)
        buttons_layout.setContentsMargins(0, 0, 0, 0)
        buttons_layout.setSpacing(6)
        self.goalkeeper_button = InteractiveButton("GK")
        self.goalkeeper_button.setToolTip("Portero")
        self.referee_button = InteractiveButton("R")
        self.referee_button.setToolTip("Árbitro")
        self.attack_button = InteractiveButton("A/D")
        self.attack_button.setToolTip("Asignar ataque y defensa")
        for button in (self.goalkeeper_button, self.referee_button, self.attack_button):
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(54)
            buttons_layout.addWidget(button)
        buttons_layout.addStretch(1)
        self.sidebar_layout.addWidget(buttons_row)

        omit_row = QWidget()
        omit_layout = QHBoxLayout(omit_row)
        omit_layout.setContentsMargins(0, 0, 0, 0)
        omit_layout.setSpacing(6)
        self.goalkeeper_skip_button = InteractiveButton("→")
        self.referee_skip_button = InteractiveButton("→")
        for button in (self.goalkeeper_skip_button, self.referee_skip_button):
            button.setFixedSize(54, 24)
            button.setStyleSheet("padding: 0px;")
            font = QFont(button.font())
            font.setPointSizeF(11.0)
            font.setBold(True)
            button.setFont(font)
            omit_layout.addWidget(button)
        omit_layout.addSpacing(54)
        omit_layout.addStretch(1)
        self.sidebar_layout.addWidget(omit_row)

        function_row = QWidget()
        function_layout = QHBoxLayout(function_row)
        function_layout.setContentsMargins(0, 0, 0, 0)
        function_layout.setSpacing(6)
        self.role_undo_button = InteractiveButton("↶")
        self.role_delete_button = InteractiveButton("🗑")
        configure_square_tool_button(self.role_undo_button, point_size=6)
        configure_square_tool_button(self.role_delete_button, point_size=11.0)
        self.role_delete_button.setToolTip("Eliminar rol del jugador seleccionado")
        function_layout.addWidget(self.role_undo_button, 0)
        function_layout.addWidget(self.role_delete_button, 0)
        function_layout.addStretch(1)
        self.sidebar_layout.addWidget(function_row)

        self.guide_label = QLabel()
        self.guide_label.setWordWrap(True)
        self.guide_label.setTextFormat(Qt.TextFormat.RichText)
        self.guide_label.setText(self._GUIDE_HTML)
        self.sidebar_layout.addWidget(self.guide_label)

        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(Qt.TextFormat.RichText)
        self.sidebar_layout.addWidget(self.status_label)

        self.status_table = QTableWidget(4, 2)
        self.status_table.setHorizontalHeaderLabels(["Rol", "Estado"])
        self.status_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.status_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.status_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.status_table.setShowGrid(False)
        self.status_table.setAlternatingRowColors(True)
        self.status_table.verticalHeader().setVisible(False)
        self.status_table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.status_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.status_table.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.sidebar_layout.addWidget(self.status_table, 0, Qt.AlignmentFlag.AlignLeft)

        self.goalkeeper_button.clicked.connect(lambda: self._select_role_mode("goalkeeper"))
        self.referee_button.clicked.connect(lambda: self._select_role_mode("referee"))
        self.goalkeeper_skip_button.clicked.connect(lambda: self._omit_role("goalkeeper"))
        self.referee_skip_button.clicked.connect(lambda: self._omit_role("referee"))
        self.attack_button.clicked.connect(self._activate_attack_mode)
        self.role_undo_button.clicked.connect(self._undo)
        self.role_delete_button.clicked.connect(self._delete_selected_role)

        self.sidebar_layout.addStretch(1)

    def on_enter(self) -> None:
        self.image_view.set_image(
            self.session.frame_result.frame if self.session.frame_result else self.session.reference_frame
        )
        self._refresh_sidebar()
        self.stateChanged.emit()

    def _redo(self) -> None:
        self.phase = "roles"
        self.special_roles = {"goalkeeper": None, "referee": None}
        self.resolved_roles.clear()
        self.cluster_result = None
        self.attacking_cluster_id = None
        self.active_role = None
        self.selected_player_index = None
        self.pending_role = None
        self.pending_player_index = None
        self.pending_action_rects = {}
        self.history = []
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _snapshot(self) -> LabelingHistorySnapshot:
        return LabelingHistorySnapshot(
            phase=self.phase,
            special_roles=dict(self.special_roles),
            resolved_roles=set(self.resolved_roles),
            cluster_result=self.cluster_result,
            attacking_cluster_id=self.attacking_cluster_id,
            active_role=self.active_role,
            selected_player_index=self.selected_player_index,
            pending_role=self.pending_role,
            pending_player_index=self.pending_player_index,
        )

    def _push_history(self) -> None:
        self.history.append(self._snapshot())

    def _restore_snapshot(self, snapshot: LabelingHistorySnapshot) -> None:
        self.phase = snapshot.phase
        self.special_roles = dict(snapshot.special_roles)
        self.resolved_roles = set(snapshot.resolved_roles)
        self.cluster_result = snapshot.cluster_result
        self.attacking_cluster_id = snapshot.attacking_cluster_id
        self.active_role = snapshot.active_role
        self.selected_player_index = snapshot.selected_player_index
        self.pending_role = snapshot.pending_role
        self.pending_player_index = snapshot.pending_player_index
        self.pending_action_rects = {}

    def _all_special_roles_assigned(self) -> bool:
        return all(self.special_roles[role] is not None for role in _ROLE_ORDER)

    def _all_special_roles_resolved(self) -> bool:
        return all(role in self.resolved_roles for role in _ROLE_ORDER)

    def _select_role_mode(self, role: str) -> None:
        if role not in _ROLE_ORDER:
            return
        assigned_player = self.special_roles.get(role)
        if self.phase == "attacking":
            self._push_history()
            self.phase = "roles"
            self.attacking_cluster_id = None
            self.pending_role = None
            self.pending_player_index = None
            self.active_role = role
            self.selected_player_index = assigned_player
        elif self.active_role == role:
            self.active_role = None
            self.pending_role = None
            self.pending_player_index = None
            self.selected_player_index = assigned_player
        else:
            self.active_role = role
            self.pending_role = None
            self.pending_player_index = None
            self.selected_player_index = assigned_player
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _other_cluster_id(self, cluster_id: int) -> int:
        return 1 if int(cluster_id) == 0 else 0

    def _undo(self) -> None:
        if not self.history:
            return
        snapshot = self.history.pop()
        self._restore_snapshot(snapshot)
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _prepare_attack_preview(self) -> None:
        if not self._all_special_roles_resolved():
            self.cluster_result = None
            self.attacking_cluster_id = None
            return
        self.cluster_result = self.session.compute_cluster_preview(self.special_roles)

    def _enter_attack_phase(self) -> None:
        self._prepare_attack_preview()
        self.phase = "attacking"
        self.attacking_cluster_id = None
        self.active_role = None
        self.pending_role = None
        self.pending_player_index = None
        self.selected_player_index = None

    def _activate_attack_mode(self) -> None:
        if not self._all_special_roles_resolved():
            return
        if self.cluster_result is None:
            self._prepare_attack_preview()
        self.phase = "attacking"
        self.active_role = None
        self.pending_role = None
        self.pending_player_index = None
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _omit_role(self, role: str) -> None:
        if role not in _ROLE_ORDER or self.phase != "roles":
            return
        self._push_history()
        self.special_roles[role] = None
        self.resolved_roles.add(role)
        self.cluster_result = None
        self.attacking_cluster_id = None
        self.active_role = None
        self.pending_role = None
        self.pending_player_index = None
        self.selected_player_index = None
        if self._all_special_roles_resolved():
            self._prepare_attack_preview()
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _role_for_player(self, player_index: int) -> str | None:
        for role, selected_index in self.special_roles.items():
            if selected_index == player_index:
                return role
        return None

    def _selected_assigned_role(self) -> str | None:
        if self.selected_player_index is None:
            return None
        return self._role_for_player(self.selected_player_index)

    def _delete_selected_role(self) -> None:
        role = self._selected_assigned_role()
        if role is None:
            return
        self._push_history()
        self.special_roles[role] = None
        self.resolved_roles.discard(role)
        self.pending_role = None
        self.pending_player_index = None
        self.cluster_result = None
        self.attacking_cluster_id = None
        if self.phase == "attacking":
            self.phase = "roles"
        self.active_role = None
        self.selected_player_index = None
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _pending_action_at(self, x_value: float, y_value: float) -> str | None:
        for action_name, rect in self.pending_action_rects.items():
            left, top, width, height = rect
            if left <= x_value <= left + width and top <= y_value <= top + height:
                return action_name
        return None

    def _labeling_tool_active(self) -> bool:
        if self.phase == "attacking":
            return True
        return self.phase == "roles" and self.active_role is not None

    def _image_cursor_shape(self, x_value: float, y_value: float) -> Qt.CursorShape | None:
        if self._pending_action_at(x_value, y_value) is not None:
            return Qt.CursorShape.PointingHandCursor
        if not self._labeling_tool_active():
            return None
        result = self.session.frame_result
        if result is None:
            return None
        return (
            Qt.CursorShape.PointingHandCursor
            if _find_player_at_point(result.players, x_value, y_value) is not None
            else None
        )

    def _confirm_pending_role(self) -> None:
        if self.pending_role is None or self.pending_player_index is None:
            return
        self._push_history()
        for other_role in _ROLE_ORDER:
            if other_role != self.pending_role and self.special_roles.get(other_role) == self.pending_player_index:
                self.special_roles[other_role] = None
                self.resolved_roles.discard(other_role)
        self.special_roles[self.pending_role] = self.pending_player_index
        self.resolved_roles.add(self.pending_role)
        self.selected_player_index = self.pending_player_index
        self.pending_role = None
        self.pending_player_index = None
        if self._all_special_roles_resolved():
            self._prepare_attack_preview()
            self.phase = "roles"
            self.active_role = None
        else:
            self.cluster_result = None
            self.attacking_cluster_id = None
            self.active_role = None
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _discard_pending_role(self) -> None:
        if self.pending_role is None:
            return
        self.pending_role = None
        self.pending_player_index = None
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _on_image_clicked(self, x_value: float, y_value: float) -> None:
        pending_action = self._pending_action_at(x_value, y_value)
        if pending_action == "confirm":
            self._confirm_pending_role()
            return
        if pending_action == "cancel":
            self._discard_pending_role()
            return
        result = self.session.frame_result
        if result is None:
            return
        player_index = _find_player_at_point(result.players, x_value, y_value)
        if player_index is None:
            if self.pending_role is None:
                self.selected_player_index = None
                self.image_view.viewport().update()
            return
        self.selected_player_index = player_index
        if self.phase == "roles":
            if self.active_role is not None:
                assigned_role = self._role_for_player(player_index)
                if assigned_role == self.active_role:
                    self.pending_role = None
                    self.pending_player_index = None
                else:
                    self.pending_role = self.active_role
                    self.pending_player_index = player_index
            else:
                self.pending_role = None
                self.pending_player_index = None
        elif self.phase == "attacking" and self.cluster_result is not None:
            cluster_id = self.cluster_result.cluster_by_player.get(player_index)
            if cluster_id is not None:
                self._push_history()
                self.attacking_cluster_id = int(cluster_id)
        self._refresh_sidebar()
        self.image_view.viewport().update()
        self.stateChanged.emit()

    def _refresh_sidebar(self) -> None:
        self.guide_label.setText(self._GUIDE_HTML)

        self.goalkeeper_button.setEnabled(True)
        self.referee_button.setEnabled(True)

        set_button_variant(
            self.goalkeeper_button,
            "accent-lime" if self.active_role == "goalkeeper" and self.phase == "roles" else "soft-lime",
        )
        set_button_variant(
            self.referee_button,
            "accent-pink" if self.active_role == "referee" and self.phase == "roles" else "soft-pink",
        )
        set_button_variant(
            self.goalkeeper_skip_button,
            "accent-lime",
        )
        self.goalkeeper_skip_button.setVisible(self.phase == "roles" and self.active_role == "goalkeeper")
        self.goalkeeper_skip_button.setEnabled(self.phase == "roles" and self.active_role == "goalkeeper")
        set_button_variant(
            self.referee_skip_button,
            "accent-pink",
        )
        self.referee_skip_button.setVisible(self.phase == "roles" and self.active_role == "referee")
        self.referee_skip_button.setEnabled(self.phase == "roles" and self.active_role == "referee")
        attack_ready = (
            self.phase == "attacking"
            or (
                self._all_special_roles_resolved()
                and self.active_role is None
                and self.pending_role is None
            )
        )
        set_button_variant(
            self.attack_button,
            "accent-split" if attack_ready else "soft-split",
        )
        self.attack_button.setVisible(True)
        self.attack_button.setEnabled(attack_ready)
        set_button_variant(self.role_undo_button, "accent-blue")
        self.role_undo_button.setEnabled(bool(self.history))
        set_button_variant(self.role_delete_button, "soft-red")
        assigned_role = self._selected_assigned_role()
        self.role_delete_button.setVisible(assigned_role is not None)
        self.role_delete_button.setEnabled(assigned_role is not None)

        if self.pending_role is not None and self.pending_player_index is not None:
            status_text = (
                f"<b>Asignación pendiente</b><br>{self._player_badge_html(self.pending_player_index)}<br>"
                f"Confirma si corresponde a <b>{_ROLE_LABELS[self.pending_role]}</b> "
                "o cancela con la ✕."
            )
        elif self.phase == "roles" and self.active_role == "goalkeeper":
            status_text = (
                "<b>Rol activo</b><br>"
                "Haz click sobre el <b>portero defensor</b> y confirma con el tick, "
                "o pulsa <b>→</b> para omitirlo."
            )
        elif self.phase == "roles" and self.active_role == "referee":
            status_text = (
                "<b>Rol activo</b><br>"
                "Haz click sobre el <b>árbitro</b> y confirma con el tick, "
                "o pulsa <b>→</b> para omitirlo."
            )
        elif self.phase == "attacking" and self.attacking_cluster_id is None:
            if self.selected_player_index is not None and self.cluster_result is not None:
                cluster_id = self.cluster_result.cluster_by_player.get(self.selected_player_index)
                if cluster_id is None:
                    status_text = (
                        f"<b>Jugador seleccionado</b><br>{self._player_badge_html(self.selected_player_index)}<br>"
                        "No forma parte de los clusters de equipo. Elige otro jugador."
                    )
                else:
                    status_text = (
                        f"<b>Jugador seleccionado</b><br>{self._player_badge_html(self.selected_player_index)}<br>"
                        "Ese jugador se usará para fijar automáticamente Ataque y Defensa."
                    )
            else:
                status_text = (
                    "<b>Elegir equipos</b><br>"
                    "Haz click sobre un jugador del <b>equipo atacante</b> para colorear "
                    "automáticamente ataque y defensa."
                )
        elif self.phase == "attacking" and self.attacking_cluster_id is not None:
            team_text = "Ataque en rojo con espada y defensa en azul con escudo."
            if self.selected_player_index is not None:
                status_text = (
                    f"<b>Equipos fijados</b><br>{self._player_badge_html(self.selected_player_index)}<br>"
                    f"{team_text}"
                )
            else:
                status_text = f"<b>Equipos fijados</b><br>{team_text}"
        elif assigned_role is not None and self.selected_player_index is not None:
            status_text = (
                f"<b>Jugador seleccionado</b><br>{self._player_badge_html(self.selected_player_index)}<br>"
                f"Asignado como <b>{_ROLE_LABELS[assigned_role]}</b>. "
                "Puedes eliminar ese rol con <b>🗑</b>."
            )
        elif self._all_special_roles_resolved():
            status_text = (
                "<b>Roles listos</b><br>"
                "Pulsa <b>A/D</b> para mostrar los equipos y escoger el atacante."
            )
        elif self.selected_player_index is not None:
            status_text = (
                f"<b>Jugador seleccionado</b><br>{self._player_badge_html(self.selected_player_index)}<br>"
                "Activa <b>GK</b> o <b>R</b> para asignarle un rol."
            )
        else:
            status_text = (
                "<b>Siguiente paso</b><br>"
                "Activa <b>GK</b> o <b>R</b> y luego selecciona un jugador para empezar."
            )
        self.status_label.setText(status_text)

        status_rows = [
            ("Portero (defensor)", self._role_state_text("goalkeeper")),
            ("Árbitro", self._role_state_text("referee")),
            ("Ataque", self._attack_state_text()),
            ("Defensa", self._defense_state_text()),
        ]
        self.status_table.setRowCount(len(status_rows))
        for row_index, (role_text, state_text) in enumerate(status_rows):
            role_item = self.status_table.item(row_index, 0)
            if role_item is None:
                role_item = QTableWidgetItem()
                self.status_table.setItem(row_index, 0, role_item)
            role_item.setText(role_text)
            role_item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)

            state_item = self.status_table.item(row_index, 1)
            if state_item is None:
                state_item = QTableWidgetItem()
                self.status_table.setItem(row_index, 1, state_item)
            state_item.setText(state_text)
            state_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            italic_font = QFont(state_item.font())
            italic_font.setItalic(True)
            state_item.setFont(italic_font)

        self._resize_status_table()

    def _resize_status_table(self) -> None:
        self.status_table.resizeColumnsToContents()
        for column_index in range(self.status_table.columnCount()):
            minimum_width = _LABELING_STATUS_COLUMN_MIN_WIDTHS[column_index]
            padding = _LABELING_STATUS_COLUMN_PADDING[column_index]
            self.status_table.setColumnWidth(
                column_index,
                max(minimum_width, self.status_table.columnWidth(column_index) + padding),
            )
        self.status_table.resizeRowsToContents()
        total_width = (
            self.status_table.frameWidth() * 2
            + self.status_table.verticalHeader().width()
            + sum(self.status_table.columnWidth(index) for index in range(self.status_table.columnCount()))
            + 6
        )
        total_height = (
            self.status_table.frameWidth() * 2
            + self.status_table.horizontalHeader().height()
            + sum(self.status_table.rowHeight(index) for index in range(self.status_table.rowCount()))
            + 4
        )
        self.status_table.setFixedWidth(total_width)
        self.status_table.setFixedHeight(total_height)

    def _role_state_text(self, role: str) -> str:
        value = self.special_roles[role]
        if value is not None:
            return "asignado"
        if role in self.resolved_roles:
            return "omitido"
        return "sin asignar"

    def _attack_state_text(self) -> str:
        if self.cluster_result is None or self.attacking_cluster_id is None:
            return "sin asignar"
        return "asignado"

    def _defense_state_text(self) -> str:
        if self.cluster_result is None or self.attacking_cluster_id is None:
            return "sin asignar"
        return "asignado"

    def _player_badge_html(self, player_index: int) -> str:
        border = qcolor_from_bgr(PALETTE.accent_blue).name()
        fill = qcolor_from_bgr(COLOR_BLUE_SOFT).name()
        text = qcolor_from_bgr(PALETTE.accent_blue).name()
        return (
            f"<span style='display:inline-block; border:1px solid {border}; "
            f"background:{fill}; color:{text}; padding:2px 7px; font-weight:700;'>"
            f"J{player_index}</span>"
        )

    def _draw_overlay(self, painter: QPainter) -> None:
        result = self.session.frame_result
        if result is None:
            return
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.pending_action_rects = {}
        for player in result.players:
            x0, y0, x1, y1 = _bbox_to_ints(player)
            is_selected = player.index == self.selected_player_index
            is_pending = player.index == self.pending_player_index and self.pending_role is not None
            if self.phase == "roles":
                assigned_role = None
                for role, selected_index in self.special_roles.items():
                    if selected_index == player.index:
                        assigned_role = role
                        break
                outline_color = _PLAYER_HIGHLIGHT_COLOR
                outline_width = 4 if is_selected else 2.4
                if is_pending:
                    outline_color = QColor(_ROLE_COLORS[self.pending_role])
                    outline_width = 4.8 if is_selected else 4.4
                    fill = QColor(_ROLE_COLORS[self.pending_role])
                    fill.setAlpha(54)
                    painter.fillRect(x0, y0, x1 - x0, y1 - y0, fill)
                elif assigned_role is not None:
                    outline_color = QColor(_ROLE_COLORS[assigned_role])
                    outline_width = 4.8 if is_selected else 3.0
                    fill = QColor(_ROLE_COLORS[assigned_role])
                    fill.setAlpha(38)
                    painter.fillRect(x0, y0, x1 - x0, y1 - y0, fill)
                outline_pen = QPen(outline_color, outline_width)
                painter.setPen(outline_pen)
                painter.drawRect(x0, y0, x1 - x0, y1 - y0)
                continue

            assigned_role = None
            for role, selected_index in self.special_roles.items():
                if selected_index == player.index:
                    assigned_role = role
                    break
            if assigned_role is not None:
                outline_color = QColor(_ROLE_COLORS[assigned_role])
                outline_width = 4.8 if is_selected else 3.0
                fill = QColor(_ROLE_COLORS[assigned_role])
                fill.setAlpha(38)
                painter.fillRect(x0, y0, x1 - x0, y1 - y0, fill)
                outline_pen = QPen(outline_color, outline_width)
                painter.setPen(outline_pen)
                painter.drawRect(x0, y0, x1 - x0, y1 - y0)
                continue
            if self.cluster_result is None:
                continue
            cluster_id = self.cluster_result.cluster_by_player.get(player.index)
            if cluster_id is None:
                outline_pen = QPen(_PLAYER_HIGHLIGHT_COLOR, 4 if is_selected else 2.4)
                painter.setPen(outline_pen)
                painter.drawRect(x0, y0, x1 - x0, y1 - y0)
                continue
            color = _cluster_qcolor(cluster_id, self.attacking_cluster_id)
            fill = QColor(color)
            fill.setAlpha(_cluster_fill_alpha(cluster_id, self.attacking_cluster_id))
            painter.fillRect(x0, y0, x1 - x0, y1 - y0, fill)
            outline_pen = QPen(color, 5.0 if is_selected else 3.4)
            painter.setPen(outline_pen)
            painter.drawRect(x0, y0, x1 - x0, y1 - y0)
            _draw_role_badge_qt(
                painter,
                (x0, y0, x1, y1),
                _cluster_role_icon(cluster_id, self.attacking_cluster_id),
                color,
                image_size=(result.frame.shape[1], result.frame.shape[0]),
            )

        if self.pending_role is not None and self.pending_player_index is not None:
            pending_player = next(
                (player for player in result.players if player.index == self.pending_player_index),
                None,
            )
            if pending_player is not None:
                x0, y0, x1, _y1 = _bbox_to_ints(pending_player)
                icon_size = 14.0
                frame_width = result.frame.shape[1]
                icon_left = x1 + 8.0
                if icon_left + icon_size > frame_width - 4:
                    icon_left = max(4.0, x0 - icon_size - 8.0)
                confirm_rect = (icon_left, max(6.0, y0 + 4.0), icon_size, icon_size)
                cancel_rect = (icon_left, confirm_rect[1] + icon_size + 2.0, icon_size, icon_size)
                self.pending_action_rects = {
                    "confirm": confirm_rect,
                    "cancel": cancel_rect,
                }
                draw_overlay_action_button(
                    painter,
                    confirm_rect,
                    border_color=qcolor_from_bgr(PALETTE.accent_green),
                    icon="check",
                    fill_alpha=238,
                )
                draw_overlay_action_button(
                    painter,
                    cancel_rect,
                    border_color=qcolor_from_bgr(COLOR_RED),
                    icon="x",
                    fill_alpha=238,
                )
        painter.restore()

    def can_continue(self) -> bool:
        if self.phase != "attacking" or self.cluster_result is None:
            return False
        return self.attacking_cluster_id is not None

    def on_next(self) -> bool:
        if self.cluster_result is None or self.attacking_cluster_id is None:
            return False
        self.session.set_labeling_context(
            self.special_roles,
            self.cluster_result,
            self.attacking_cluster_id,
        )
        labels = self.session.build_labels_from_ui(
            self.special_roles,
            self.cluster_result,
            self.attacking_cluster_id,
        )
        self.session.set_labels(labels)
        return True

    def next_label(self) -> str:
        return "Cerrar"


class ResultsPage(WorkflowPage):
    def __init__(self, session: WorkflowSession) -> None:
        super().__init__(
            session,
            title="Resultados",
            subtitle="Revisa la decisión final y las visualizaciones exportadas.",
        )
        self.ready = False
        self.thread: QThread | None = None
        self.worker: FunctionWorker | None = None
        self.error_text: str | None = None

        self.tabs = QTabWidget()
        self.views: dict[str, ImageGraphicsView] = {}
        for key, label in (
            ("annotated", "Frame anotado"),
            ("team", "Team clusters"),
            ("homography", "Plano homografía"),
        ):
            view = ImageGraphicsView()
            view.setMinimumHeight(340)
            self.views[key] = view
            self.tabs.addTab(view, label)
        self.tabs.setDocumentMode(True)
        self.main_layout.addWidget(self.tabs, 1)

        self.birds_label = QLabel("Bird's-eye")
        self.birds_label.setStyleSheet("font-weight: 700;")
        self.birds_view = ImageGraphicsView()
        self.birds_view.setMinimumHeight(240)
        self.views["birds"] = self.birds_view
        self.sidebar_layout.addWidget(self.birds_label)
        self.sidebar_layout.addWidget(self.birds_view, 1)

        self.progress = IndeterminateProgressBar()
        self.progress.setMinimumWidth(220)
        self.sidebar_layout.addWidget(self.progress)
        self.summary = QLabel("Generando resultados…")
        self.summary.setWordWrap(True)
        self.sidebar_layout.addWidget(self.summary)
        self.sidebar_layout.addStretch(1)

    def on_enter(self) -> None:
        if self.ready:
            self.stateChanged.emit()
            return
        if self.thread is None:
            self._start_worker()

    def _start_worker(self) -> None:
        self.thread = QThread(self)
        self.worker = FunctionWorker(self.session.finalize)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self._on_ready)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished.connect(self.thread.quit)
        self.worker.failed.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.failed.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)
        self.thread.start()

    def _on_ready(self, _result) -> None:
        self.ready = True
        self.progress.set_complete()
        self.views["annotated"].set_image(self.session.annotated_frame)
        self.birds_view.set_image(self.session.birds_eye)
        self.views["team"].set_image(self.session.debug_images.get("teams_cluster.jpg"))
        self.views["homography"].set_image(self.session.debug_images.get("homography_plane.jpg"))
        decision = self.session.offside_decision
        if decision is None:
            self.summary.setText("No había suficientes defensores para calcular la línea de fuera de juego.")
        else:
            self.summary.setText(
                f"Línea de fuera de juego: {decision.offside_x:.2f} m\n"
                f"Último defensor: J{decision.last_defender_index}\n"
                "Resultados guardados en images/ y JSON."
            )
        self.worker = None
        self.thread = None
        self.stateChanged.emit()

    def _on_failed(self, error_text: str) -> None:
        self.error_text = error_text
        self.progress.set_failed()
        self.summary.setText("No se pudieron generar los resultados.")
        self.worker = None
        self.thread = None
        self.stateChanged.emit()

    def can_continue(self) -> bool:
        return self.ready and self.error_text is None

    def next_label(self) -> str:
        return "Cerrar"


class WorkflowWindow(QMainWindow):
    """Main editorial shell orchestrating the workflow pages."""

    APP_TITLE = "BOLA: Basic Offside Line Assistance"
    APP_SUBTITLE = "Herramienta semiautomática para la detección de fuera de juego."

    def __init__(self, session: WorkflowSession) -> None:
        super().__init__()
        self.session = session
        self.completed = False
        self.steps = [
            WizardStep("Inicio"),
            WizardStep("Calibración"),
            WizardStep("Equipos"),
        ]
        self.pages: list[WorkflowPage] = [
            StartPage(session),
            CalibrationPage(session),
            LabelingPage(session),
        ]
        self.current_index = 0

        self.setWindowTitle("Asistente arbitral")
        self.resize(1440, 900)
        self.setMinimumSize(960, 640)

        central = QWidget()
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(20, 20, 14, 14)
        central_layout.setSpacing(10)

        self.title_label = QLabel()
        self.title_label.setObjectName("titleLabel")
        self.subtitle_label = QLabel()
        self.subtitle_label.setObjectName("subtitleLabel")
        self.subtitle_label.setWordWrap(True)
        central_layout.addWidget(self.title_label)
        central_layout.addWidget(self.subtitle_label)

        self.stepper = StepperWidget()
        self.stepper.setMaximumWidth(820)
        stepper_row = QHBoxLayout()
        stepper_row.setContentsMargins(0, 0, 0, 0)
        stepper_row.setSpacing(0)
        stepper_row.addWidget(self.stepper)
        stepper_row.addStretch(1)
        central_layout.addLayout(stepper_row)

        self.page_container = QFrame()
        page_layout = QVBoxLayout(self.page_container)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.setSpacing(0)
        for page in self.pages:
            page.hide()
            page.stateChanged.connect(self._refresh_chrome)
            page_layout.addWidget(page)
        central_layout.addWidget(self.page_container, 1)

        nav = QFrame()
        nav.setObjectName("surfaceCard")
        nav_layout = QHBoxLayout(nav)
        nav_layout.setContentsMargins(12, 9, 12, 9)
        nav_layout.setSpacing(8)
        nav_layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self.back_button = InteractiveButton("Atrás")
        self.cancel_button = InteractiveButton("Cancelar")
        self.start_load_json_button = InteractiveButton("Cargar JSON")
        self.start_fresh_button = InteractiveButton("Empezar de cero")
        self.next_button = InteractiveButton("Continuar")
        for button in (
            self.cancel_button,
            self.start_fresh_button,
            self.start_load_json_button,
            self.back_button,
            self.next_button,
        ):
            button.setFixedHeight(31)
        set_button_variant(self.start_load_json_button, "primary")
        set_button_variant(self.start_fresh_button, "accent-blue")
        set_button_variant(self.next_button, "primary")
        nav_layout.addWidget(self.cancel_button, 0, Qt.AlignmentFlag.AlignVCenter)
        nav_layout.addStretch(1)
        nav_layout.addWidget(self.start_fresh_button, 0, Qt.AlignmentFlag.AlignVCenter)
        nav_layout.addWidget(self.start_load_json_button, 0, Qt.AlignmentFlag.AlignVCenter)
        nav_layout.addWidget(self.back_button, 0, Qt.AlignmentFlag.AlignVCenter)
        nav_layout.addWidget(self.next_button, 0, Qt.AlignmentFlag.AlignVCenter)
        central_layout.addWidget(nav)

        self.setCentralWidget(central)

        self.back_button.clicked.connect(self._go_back)
        self.cancel_button.clicked.connect(self.close)
        self.start_load_json_button.clicked.connect(self._start_with_cached)
        self.start_fresh_button.clicked.connect(self._start_from_scratch)
        self.next_button.clicked.connect(self._go_next)

        quit_action = QAction("Cerrar", self)
        quit_action.triggered.connect(self.close)
        self.addAction(quit_action)
        quit_action.setShortcut("Ctrl+Q")

        fullscreen_action = QAction("Pantalla completa", self)
        fullscreen_action.triggered.connect(self._toggle_fullscreen)
        fullscreen_action.setShortcut("F11")
        self.addAction(fullscreen_action)

        exit_fullscreen_action = QAction("Salir de pantalla completa", self)
        exit_fullscreen_action.triggered.connect(self._exit_fullscreen)
        exit_fullscreen_action.setShortcut("Escape")
        self.addAction(exit_fullscreen_action)

        self.pages[self.current_index].show()
        self.pages[self.current_index].on_enter()
        self._refresh_chrome()

    def _refresh_chrome(self) -> None:
        page = self.pages[self.current_index]
        self.title_label.setText(self.APP_TITLE)
        self.subtitle_label.setText(self.APP_SUBTITLE)
        self.stepper.set_steps([step.name for step in self.steps], self.current_index)
        is_start_page = self.current_index == 0 and isinstance(page, StartPage)
        back_visible = self.current_index > 0 and page.back_enabled()
        self.back_button.setVisible(back_visible)
        self.back_button.setEnabled(back_visible)
        show_cached_start = is_start_page and bool(self.session.cached_pitch_pairs)
        self.start_load_json_button.setVisible(show_cached_start)
        self.start_load_json_button.setEnabled(show_cached_start)
        self.start_fresh_button.setVisible(is_start_page)
        self.start_fresh_button.setEnabled(is_start_page)
        self.start_fresh_button.setText("Empezar de cero" if show_cached_start else "Empezar")
        set_button_variant(self.start_load_json_button, "primary")
        set_button_variant(self.start_fresh_button, "accent-blue" if show_cached_start else "primary")
        can_continue = page.can_continue()
        self.next_button.setText(page.next_label())
        self.next_button.setEnabled(can_continue)
        set_button_variant(self.next_button, "primary" if can_continue else "pending")
        self.next_button.setVisible(not is_start_page)

    def _switch_to(self, index: int) -> None:
        self.pages[self.current_index].hide()
        self.current_index = index
        self.pages[self.current_index].show()
        self.pages[self.current_index].on_enter()
        self._refresh_chrome()

    def _go_back(self) -> None:
        if self.current_index <= 0:
            return
        self._switch_to(self.current_index - 1)

    def _go_next(self) -> None:
        page = self.pages[self.current_index]
        if not page.can_continue():
            return
        try:
            accepted = page.on_next()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Asistente arbitral", str(exc))
            return
        if not accepted:
            self._refresh_chrome()
            return
        if isinstance(page, CalibrationPage):
            if not self._run_processing_transition():
                self._refresh_chrome()
                return
        if self.current_index == len(self.pages) - 1:
            self.completed = True
            self.close()
            return
        self._switch_to(self.current_index + 1)

    def _start_with_cached(self) -> None:
        if self.current_index != 0:
            return
        start_page = self.pages[0]
        if not isinstance(start_page, StartPage) or not self.session.cached_pitch_pairs:
            return
        start_page._select_cached()
        self._switch_to(1)

    def _start_from_scratch(self) -> None:
        if self.current_index != 0:
            return
        start_page = self.pages[0]
        if not isinstance(start_page, StartPage):
            return
        start_page._select_fresh()
        self._switch_to(1)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            return
        self.showFullScreen()

    def _exit_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()

    def _run_processing_transition(self) -> bool:
        if self.session.frame_result is not None:
            return True
        dialog = ProcessingTransitionDialog(self.session, self)
        _result, error_text = dialog.run_and_wait()
        if error_text is not None:
            QMessageBox.critical(
                self,
                "Procesado",
                "No se pudo completar el procesado antes de abrir la etapa de equipos.\n\n"
                f"{error_text}",
            )
            return False
        return True


def _configure_application_font(app: QApplication) -> None:
    regular_path = resolve_font_path("regular")
    bold_path = resolve_font_path("bold")
    family = None
    for path in (regular_path, bold_path):
        font_id = QFontDatabase.addApplicationFont(path)
        if font_id != -1:
            families = QFontDatabase.applicationFontFamilies(font_id)
            if families:
                family = families[0]
    font = app.font()
    font.setFamily(family or TYPOGRAPHY.family_name)
    font.setPointSize(10)
    app.setFont(font)


def run_workflow_window(session: WorkflowSession) -> bool:
    """Launch the editorial Qt wizard and return whether it completed successfully."""
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

    session.prepare()
    app = QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QApplication([])
    app.setStyle("Fusion")
    _configure_application_font(app)
    app.setStyleSheet(qt_stylesheet())

    window = WorkflowWindow(session)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        window.show()
    else:
        window.showFullScreen()

    if owns_app:
        app.exec()
    return window.completed
