"""Shared Qt widgets for the guided workflow shell."""

from __future__ import annotations

import traceback
from typing import Callable

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..style import COLOR_BLUE, COLOR_GREEN, COLOR_MUTED, COLOR_RED, METRICS, PALETTE


def qcolor_from_bgr(bgr: tuple[int, int, int], alpha: int = 255) -> QColor:
    return QColor(bgr[2], bgr[1], bgr[0], alpha)


def numpy_to_qimage(image: np.ndarray) -> QImage:
    """Convert a BGR/RGB numpy image into a detached QImage."""
    if image.ndim != 3:
        raise ValueError("Expected an HxWxC image.")
    if image.shape[2] == 3:
        rgb = image[:, :, ::-1].copy()
        qimage = QImage(
            rgb.data,
            rgb.shape[1],
            rgb.shape[0],
            rgb.strides[0],
            QImage.Format.Format_RGB888,
        )
        return qimage.copy()
    if image.shape[2] == 4:
        rgba = image[:, :, [2, 1, 0, 3]].copy()
        qimage = QImage(
            rgba.data,
            rgba.shape[1],
            rgba.shape[0],
            rgba.strides[0],
            QImage.Format.Format_RGBA8888,
        )
        return qimage.copy()
    raise ValueError("Unsupported channel count for QImage conversion.")


def numpy_to_qpixmap(image: np.ndarray) -> QPixmap:
    return QPixmap.fromImage(numpy_to_qimage(image))


class FunctionWorker(QObject):
    """Execute a callable in a dedicated QThread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[], object]) -> None:
        super().__init__()
        self._fn = fn

    @Slot()
    def run(self) -> None:
        try:
            result = self._fn()
        except Exception:
            self.failed.emit(traceback.format_exc())
            return
        self.finished.emit(result)


class InteractiveButton(QPushButton):
    """Push button that advertises interactivity through the pointing-hand cursor."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._sync_cursor()

    def changeEvent(self, event) -> None:  # noqa: N802
        super().changeEvent(event)
        if event.type() == QEvent.Type.EnabledChange:
            self._sync_cursor()

    def _sync_cursor(self) -> None:
        self.setCursor(
            Qt.CursorShape.PointingHandCursor
            if self.isEnabled()
            else Qt.CursorShape.ArrowCursor
        )


class IndeterminateProgressBar(QWidget):
    """Thin indeterminate progress bar with a smooth custom animation."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(6)
        self.setMaximumHeight(6)
        self._offset = 0.0
        self._state = "running"
        self._timer = QTimer(self)
        self._timer.setInterval(24)
        self._timer.timeout.connect(self._advance)
        self._timer.start()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(220, 6)

    def set_complete(self) -> None:
        self._state = "complete"
        self._timer.stop()
        self.update()

    def set_failed(self) -> None:
        self._state = "failed"
        self._timer.stop()
        self.update()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._timer.stop()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        if self._state == "running":
            self._timer.start()
        super().showEvent(event)

    def _advance(self) -> None:
        span = max(1.0, float(self.width()) + 72.0)
        self._offset = (self._offset + 2.4) % span
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        track_rect = self.rect().adjusted(0, 0, 0, -1)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(qcolor_from_bgr(PALETTE.surface_alt))
        painter.drawRect(track_rect)

        fill_color = PALETTE.accent_blue
        if self._state == "failed":
            fill_color = PALETTE.accent_red

        painter.setBrush(qcolor_from_bgr(fill_color))
        if self._state in {"complete", "failed"}:
            painter.drawRect(track_rect)
            return

        chunk_width = min(max(56.0, float(self.width()) * 0.2), 84.0)
        start_x = self._offset - chunk_width
        chunk_rect = QRectF(start_x, 0.0, chunk_width, float(track_rect.height()))
        painter.drawRect(chunk_rect)
        if chunk_rect.right() > float(track_rect.width()):
            wrap_rect = QRectF(
                0.0,
                0.0,
                chunk_rect.right() - float(track_rect.width()),
                float(track_rect.height()),
            )
            painter.drawRect(wrap_rect)


class CalibrationQualityBar(QWidget):
    """Compact quality scale for the calibration error."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.setFixedWidth(232)
        self.setMinimumHeight(34)
        self.setMaximumHeight(34)
        self._error_px: float | None = None

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(232, 34)

    def set_error(self, error_px: float | None) -> None:
        self._error_px = None if error_px is None else max(0.0, float(error_px))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        if self._error_px is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        bar_rect = QRectF(4.0, 20.0, max(1.0, float(self.width()) - 8.0), 4.0)
        segment_width = bar_rect.width() / 3.0
        segment_colors = (
            qcolor_from_bgr(PALETTE.accent_red),
            qcolor_from_bgr(PALETTE.accent_warning),
            qcolor_from_bgr(PALETTE.accent_green),
        )

        painter.setPen(Qt.PenStyle.NoPen)
        for index, color in enumerate(segment_colors):
            segment_rect = QRectF(
                bar_rect.left() + segment_width * index,
                bar_rect.top(),
                segment_width,
                bar_rect.height(),
            )
            painter.fillRect(segment_rect, color)

        painter.setPen(QPen(qcolor_from_bgr(PALETTE.border), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(bar_rect)

        clamped_error = min(max(self._error_px, 0.0), 20.0)
        if clamped_error <= 5.0:
            ratio = (2.0 / 3.0) + ((5.0 - clamped_error) / 5.0) * (1.0 / 3.0)
        elif clamped_error <= 10.0:
            ratio = (1.0 / 3.0) + ((10.0 - clamped_error) / 5.0) * (1.0 / 3.0)
        else:
            ratio = max(0.0, (1.0 / 3.0) - ((clamped_error - 10.0) / 10.0) * (1.0 / 3.0))

        marker_x = bar_rect.left() + ratio * bar_rect.width()
        marker_color = qcolor_from_bgr(PALETTE.accent_blue)
        painter.setPen(QPen(marker_color, 1.2))
        painter.drawLine(
            QPointF(marker_x, bar_rect.top() - 1.0),
            QPointF(marker_x, bar_rect.center().y()),
        )
        value_font = QFont(self.font())
        value_font.setPointSizeF(max(9.0, value_font.pointSizeF() - 1.6))
        value_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(value_font)
        painter.setPen(marker_color)
        value_width = 72.0
        value_left = max(0.0, min(marker_x - value_width / 2.0, float(self.width()) - value_width))
        value_rect = QRectF(value_left, 0.0, value_width, 14.0)
        painter.drawText(value_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, f"{self._error_px:.1f}px")
        painter.setBrush(marker_color)
        painter.setPen(QPen(qcolor_from_bgr(PALETTE.white), 1.0))
        painter.drawEllipse(QPointF(marker_x, bar_rect.top() - 4.0), 3.6, 3.6)


class ImageGraphicsView(QGraphicsView):
    """Zoomable graphics view with an image background and optional foreground overlay."""

    imageClicked = Signal(float, float)
    imagePressed = Signal(float, float)
    imageMoved = Signal(float, float)
    imageReleased = Signal(float, float)
    imageHovered = Signal(float, float)
    imageHoverLeft = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        zoom_enabled: bool = True,
        pan_enabled: bool = True,
        native_size_default: bool = False,
    ) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
            | QPainter.RenderHint.TextAntialiasing
        )
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag if pan_enabled else QGraphicsView.DragMode.NoDrag
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setBackgroundBrush(qcolor_from_bgr(PALETTE.surface_alt))
        self.setMouseTracking(True)

        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self._overlay_renderer: Callable[[QPainter], None] | None = None
        self._auto_fit = True
        self._zoom_enabled = zoom_enabled
        self._native_size_default = native_size_default
        self._press_scene_pos: QPointF | None = None
        self._drag_distance = 0.0
        self._minimum_scale = 1.0 if native_size_default else 0.0
        self._middle_panning = False
        self._middle_pan_last_pos: QPointF | None = None
        self._cursor_resolver: Callable[[float, float], Qt.CursorShape | None] | None = None

    def set_image(self, image: np.ndarray | None) -> None:
        if image is None:
            self._pixmap_item.setPixmap(QPixmap())
            self._scene.setSceneRect(0, 0, 1, 1)
            self._auto_fit = True
            self._minimum_scale = 0.0
            self.viewport().update()
            return
        pixmap = numpy_to_qpixmap(image)
        self._pixmap_item.setPixmap(pixmap)
        self._scene.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self._auto_fit = True
        self.fit_image()
        self.viewport().update()

    def fit_image(self) -> None:
        if self._pixmap_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._minimum_scale = max(0.0001, float(self.transform().m11()))

    def set_overlay_renderer(self, renderer: Callable[[QPainter], None] | None) -> None:
        self._overlay_renderer = renderer
        self.viewport().update()

    def set_cursor_resolver(
        self,
        resolver: Callable[[float, float], Qt.CursorShape | None] | None,
    ) -> None:
        self._cursor_resolver = resolver
        self.viewport().unsetCursor()

    def resizeEvent(self, event) -> None:  # noqa: N802
        focus_point = self.mapToScene(self.viewport().rect().center())
        super().resizeEvent(event)
        if self._auto_fit:
            self.fit_image()
            return
        self.centerOn(focus_point)

    def wheelEvent(self, event) -> None:  # noqa: N802
        if not self._zoom_enabled:
            event.ignore()
            return
        if self._pixmap_item.pixmap().isNull():
            super().wheelEvent(event)
            return
        zoom_factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        current_scale = max(0.0001, float(self.transform().m11()))
        next_scale = current_scale * zoom_factor
        if zoom_factor < 1.0 and next_scale < self._minimum_scale:
            if current_scale <= self._minimum_scale + 1e-6:
                event.ignore()
                return
            zoom_factor = self._minimum_scale / current_scale
        self._auto_fit = False
        self.scale(zoom_factor, zoom_factor)

    def _bounded_scene_pos(self, point: QPointF) -> QPointF | None:
        bounds = self._scene.sceneRect()
        if bounds.isNull():
            return None
        clamped_x = min(bounds.right(), max(bounds.left(), point.x()))
        clamped_y = min(bounds.bottom(), max(bounds.top(), point.y()))
        bounded = QPointF(clamped_x, clamped_y)
        if not bounds.contains(bounded):
            return None
        return bounded

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton and not self._pixmap_item.pixmap().isNull():
            self._middle_panning = True
            self._middle_pan_last_pos = event.position()
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self._bounded_scene_pos(self.mapToScene(event.position().toPoint()))
            self._press_scene_pos = scene_pos
            self._drag_distance = 0.0
            if scene_pos is not None:
                self.imagePressed.emit(scene_pos.x(), scene_pos.y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._middle_panning and self._middle_pan_last_pos is not None:
            delta = event.position() - self._middle_pan_last_pos
            self._middle_pan_last_pos = event.position()
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(round(delta.x()))
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(round(delta.y()))
            )
            event.accept()
            return
        scene_pos = self._bounded_scene_pos(self.mapToScene(event.position().toPoint()))
        if scene_pos is not None:
            self.imageHovered.emit(scene_pos.x(), scene_pos.y())
            if self._cursor_resolver is not None and not (event.buttons() & Qt.MouseButton.LeftButton):
                cursor_shape = self._cursor_resolver(scene_pos.x(), scene_pos.y())
                self.viewport().setCursor(cursor_shape or Qt.CursorShape.ArrowCursor)
        if (
            scene_pos is not None
            and self._press_scene_pos is not None
            and event.buttons() & Qt.MouseButton.LeftButton
        ):
            self._drag_distance = max(
                self._drag_distance,
                float((scene_pos - self._press_scene_pos).manhattanLength()),
            )
            self.imageMoved.emit(scene_pos.x(), scene_pos.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.MiddleButton and self._middle_panning:
            self._middle_panning = False
            self._middle_pan_last_pos = None
            self.viewport().unsetCursor()
            event.accept()
            return
        scene_pos = self._bounded_scene_pos(self.mapToScene(event.position().toPoint()))
        if event.button() == Qt.MouseButton.LeftButton:
            if scene_pos is not None:
                self.imageReleased.emit(scene_pos.x(), scene_pos.y())
                if self._press_scene_pos is not None and self._drag_distance < 6.0:
                    self.imageClicked.emit(scene_pos.x(), scene_pos.y())
            self._press_scene_pos = None
            self._drag_distance = 0.0
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if not self._middle_panning:
            self.viewport().unsetCursor()
        self.imageHoverLeft.emit()
        super().leaveEvent(event)

    def drawForeground(self, painter: QPainter, rect) -> None:  # noqa: N802
        super().drawForeground(painter, rect)
        if self._overlay_renderer is not None:
            self._overlay_renderer(painter)


class StepperWidget(QWidget):
    """Lightweight horizontal stepper used by the editorial wizard shell."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._steps: list[str] = []
        self._current_index = 0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(METRICS.stepper_height)

    def set_steps(self, steps: list[str], current_index: int) -> None:
        self._steps = list(steps)
        self._current_index = max(0, min(current_index, max(0, len(self._steps) - 1)))
        self.update()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(780, METRICS.stepper_height)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._steps:
            return

        painter = QPainter(self)
        painter.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.TextAntialiasing
        )

        rect = self.rect().adjusted(22, 6, -22, -6)
        count = len(self._steps)
        if count == 1:
            step_positions = [rect.center().x()]
        else:
            right_padding = 96.0
            usable_width = max(1.0, float(rect.width()) - right_padding)
            step_positions = [
                rect.left() + usable_width * index / (count - 1)
                for index in range(count)
            ]

        line_y = rect.top() + 15
        point_gap = 6.0
        base_radius = 5.5
        active_radius = 7.0

        pending_pen = QPen(qcolor_from_bgr(PALETTE.border), 1.4)
        pending_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        done_pen = QPen(qcolor_from_bgr(PALETTE.accent_blue), 3.4)
        done_pen.setCapStyle(Qt.PenCapStyle.RoundCap)

        for index in range(count - 1):
            start_radius = active_radius if index == self._current_index else base_radius
            end_radius = active_radius if index + 1 == self._current_index else base_radius
            start_x = step_positions[index] + start_radius + point_gap
            end_x = step_positions[index + 1] - end_radius - point_gap
            painter.setPen(done_pen if index < self._current_index else pending_pen)
            painter.drawLine(QPointF(start_x, line_y), QPointF(end_x, line_y))

        for index, step in enumerate(self._steps):
            is_done = index < self._current_index
            is_active = index == self._current_index
            radius = active_radius if is_active else base_radius

            if is_done:
                fill = qcolor_from_bgr(PALETTE.accent_blue)
                border = qcolor_from_bgr(PALETTE.accent_blue)
                border_width = 1.5
            elif is_active:
                fill = qcolor_from_bgr(PALETTE.white)
                border = qcolor_from_bgr(PALETTE.accent_blue)
                border_width = 2.2
            else:
                fill = qcolor_from_bgr(PALETTE.surface)
                border = qcolor_from_bgr(PALETTE.border)
                border_width = 1.3

            painter.setPen(QPen(border, border_width))
            painter.setBrush(fill)
            painter.drawEllipse(QPointF(step_positions[index], line_y), radius, radius)
            if is_active:
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(qcolor_from_bgr(PALETTE.accent_blue))
                painter.drawEllipse(QPointF(step_positions[index], line_y), 2.6, 2.6)

            label_font = QFont(self.font())
            label_font.setPointSizeF(max(9.5, label_font.pointSizeF() - 0.2))
            label_font.setWeight(QFont.Weight.DemiBold if is_active else QFont.Weight.Medium)
            painter.setFont(label_font)
            painter.setPen(
                qcolor_from_bgr(PALETTE.accent_blue if is_active else PALETTE.text_muted)
                if not is_done
                else qcolor_from_bgr(PALETTE.text)
            )
            label_width = 164.0
            label_left = step_positions[index] - label_width / 2.0
            label_rect = QRectF(label_left, line_y + 14, label_width, 26)
            painter.drawText(label_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, step)


def make_card(title: str, subtitle: str | None = None, *, object_name: str = "surfaceCard") -> QFrame:
    """Create a standard card container with an optional subtitle."""
    frame = QFrame()
    frame.setObjectName(object_name)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(6)
    title_label = QLabel(title)
    title_label.setStyleSheet("font-weight: 700;")
    layout.addWidget(title_label)
    if subtitle:
        subtitle_label = QLabel(subtitle)
        subtitle_label.setObjectName("mutedLabel")
        subtitle_label.setWordWrap(True)
        layout.addWidget(subtitle_label)
    return frame


def configure_square_tool_button(
    button: QPushButton,
    *,
    point_size: float,
    size: int = 38,
) -> None:
    """Apply the standard square tool-button sizing used across the wizard."""
    button.setFixedSize(size, size)
    button.setMinimumSize(size, size)
    button.setMaximumSize(size, size)
    button.setStyleSheet("padding: 0px;")
    font = QFont(button.font())
    font.setPointSizeF(point_size)
    button.setFont(font)


def _draw_overlay_icon(
    painter: QPainter,
    rect: tuple[float, float, float, float],
    *,
    color: QColor,
    icon: str,
) -> None:
    left, top, width, height = rect
    center_x = left + width / 2.0
    center_y = top + height / 2.0
    pen = QPen(color, 1.45 if icon == "check" else 1.4)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    if icon == "check":
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)
    if icon == "check":
        painter.drawLine(
            QPointF(center_x - width * 0.22, center_y + height * 0.04),
            QPointF(center_x - width * 0.05, center_y + height * 0.21),
        )
        painter.drawLine(
            QPointF(center_x - width * 0.05, center_y + height * 0.21),
            QPointF(center_x + width * 0.24, center_y - height * 0.20),
        )
        return
    if icon == "x":
        painter.drawLine(
            QPointF(center_x - width * 0.18, center_y - height * 0.18),
            QPointF(center_x + width * 0.18, center_y + height * 0.18),
        )
        painter.drawLine(
            QPointF(center_x - width * 0.18, center_y + height * 0.18),
            QPointF(center_x + width * 0.18, center_y - height * 0.18),
        )
        return
    raise ValueError(f"Unsupported overlay action icon: {icon}")


def draw_overlay_action_button(
    painter: QPainter,
    rect: tuple[float, float, float, float],
    *,
    border_color: QColor,
    icon: str,
    fill_alpha: int = 220,
) -> None:
    """Draw a tiny overlay action button with a semantic icon."""
    left, top, width, height = rect
    fill_color = QColor(qcolor_from_bgr(PALETTE.surface))
    fill_color.setAlpha(fill_alpha)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(border_color, 1))
    painter.setBrush(fill_color)
    painter.drawRect(left, top, width, height)
    _draw_overlay_icon(painter, rect, color=border_color, icon=icon)
    painter.restore()


def set_button_variant(button, variant: str) -> None:
    button.setProperty("variant", variant)
    button.style().unpolish(button)
    button.style().polish(button)
