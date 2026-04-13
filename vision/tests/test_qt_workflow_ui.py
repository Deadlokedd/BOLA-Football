"""Qt workflow shell tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import Qt

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.app.session import CalibrationReview
from src.domain import settings
from src.domain.models import FrameProcessingResult, PitchPair, PlayerProjection
from src.rendering.debug_visualization import (
    _COLOR_ATTACKER_DEBUG,
    _COLOR_DEFENDER_DEBUG,
)
from src.services.team_color_classifier import UniformClusterResult
from src.ui.pitch_calibration import draw_reference_pitch
from src.ui.qt.window import (
    WorkflowWindow,
    _cluster_qcolor,
    _cluster_role_icon,
    _pitch_reference_positions,
)
from src.ui.style import resolve_font_path


def _player(
    index: int,
    bbox: tuple[float, float, float, float],
) -> PlayerProjection:
    return PlayerProjection(
        index=index,
        keypoints_body17=np.zeros((17, 2), dtype=np.float32),
        anchor_name="left_heel",
        anchor_pitch_xy=np.zeros(2, dtype=np.float32),
        projected_keypoints={"left_heel": np.zeros(2, dtype=np.float32)},
        bbox=np.array(bbox, dtype=np.float32),
        bbox_score=0.9,
    )


def _pitch_pair(point_id: int, image_point: tuple[float, float]) -> PitchPair:
    return PitchPair(
        point_id=point_id,
        image_point=image_point,
        pitch_point=settings.PITCH_REFERENCE_POINTS[point_id],
    )


class DummySession:
    def __init__(
        self,
        *,
        cached_pitch_pairs: list[PitchPair] | None = None,
        processed_ready: bool = True,
    ) -> None:
        self.video_file = "dummy.mp4"
        self.target_sec = 12.0
        self.intrinsics_source = None
        self.cached_pitch_pairs = cached_pitch_pairs
        self.calibration_source = "undecided" if cached_pitch_pairs else "fresh"
        self.pitch_pairs = None
        self.labels = None
        self.offside_decision = None
        self.storage = SimpleNamespace(pitch_pairs_path=Path("data/preload/pitch_pairs_dummy.json"))
        self.reference_frame = np.full((240, 320, 3), 245, dtype=np.uint8)
        self._processed_result = FrameProcessingResult(
            frame=self.reference_frame.copy(),
            players=[
                _player(0, (20, 30, 70, 160)),
                _player(1, (120, 35, 180, 170)),
            ],
        )
        self.frame_result = self._processed_result if processed_ready else None
        self.annotated_frame = self.reference_frame.copy()
        self.birds_eye = np.full((240, 320, 3), 255, dtype=np.uint8)
        self.debug_images = {
            "teams_cluster.jpg": self.reference_frame.copy(),
            "homography_plane.jpg": self.reference_frame.copy(),
        }
        self.ensure_processed_calls = 0

    def prepare(self) -> None:
        return None

    def build_calibration_review(self, pitch_pairs: list[PitchPair]) -> CalibrationReview:
        return CalibrationReview(
            reprojected_points={},
            mean_error_px=1.2,
            max_error_px=2.5,
            max_error_point_id=pitch_pairs[0].point_id if pitch_pairs else None,
        )

    def use_cached_pitch_pairs(self) -> None:
        self.pitch_pairs = list(self.cached_pitch_pairs or [])

    def set_pitch_pairs(self, pitch_pairs: list[PitchPair]) -> None:
        self.pitch_pairs = list(pitch_pairs)

    def ensure_processed(self) -> FrameProcessingResult:
        self.ensure_processed_calls += 1
        self.frame_result = self._processed_result
        return self.frame_result

    def compute_cluster_preview(self, special_roles: dict[str, int | None]) -> UniformClusterResult:
        del special_roles
        return UniformClusterResult(
            samples=[],
            invalid_player_indices=[],
            cluster_by_player={0: 0, 1: 1},
            centers=np.zeros((2, 2), dtype=np.float32),
        )

    def build_labels_from_ui(
        self,
        special_roles: dict[str, int | None],
        cluster_result: UniformClusterResult,
        attacking_cluster_id: int,
    ) -> list[str | None]:
        del special_roles
        del cluster_result
        if attacking_cluster_id == 0:
            return [settings.ATTACKING_TEAM_LABEL, settings.DEFENDING_TEAM_LABEL]
        return [settings.DEFENDING_TEAM_LABEL, settings.ATTACKING_TEAM_LABEL]

    def set_labels(self, labels: list[str | None]) -> None:
        self.labels = list(labels)

    def finalize(self) -> None:
        return None


def test_style_resolves_existing_font_path() -> None:
    assert Path(resolve_font_path("regular")).exists()
    assert Path(resolve_font_path("bold")).exists()


def test_selected_image_point_turns_red_in_pitch_reference() -> None:
    pitch = draw_reference_pitch(
        selections=[_pitch_pair(20, (10.0, 10.0))],
        selected_point_id=20,
    )
    point_x, point_y = _pitch_reference_positions()[20]
    pixel = tuple(int(value) for value in pitch[point_y, point_x])

    assert pixel[2] > pixel[1]
    assert pixel[2] > pixel[0]


def test_workflow_window_has_four_steps(qtbot) -> None:
    window = WorkflowWindow(DummySession())
    qtbot.addWidget(window)
    start_page = window.pages[0]
    assert len(window.pages) == 4
    assert window.windowTitle() == "Asistente arbitral"
    assert not window.start_fresh_button.isHidden()
    assert window.start_fresh_button.text() == "Empezar"
    assert window.start_fresh_button.property("variant") == "primary"
    assert "JSON homografía" not in start_page.info_label.text()
    assert "JSON etiquetas de equipos" not in start_page.info_label.text()
    assert start_page.help_label.isHidden()
    assert window.next_button.isHidden()
    assert window.back_button.isHidden()


def test_calibration_page_blocks_continue_without_pairs(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    assert window.current_index == 1
    assert not window.next_button.isEnabled()


def test_results_page_keeps_birds_eye_in_right_column(qtbot) -> None:
    window = WorkflowWindow(DummySession())
    qtbot.addWidget(window)
    results_page = window.pages[3]

    assert [results_page.tabs.tabText(index) for index in range(results_page.tabs.count())] == [
        "Frame anotado",
        "Team clusters",
        "Plano homografía",
    ]
    assert results_page.views["birds"] is results_page.birds_view
    assert results_page.birds_label.text() == "Bird's-eye"
    assert results_page.main_layout.itemAt(0).widget() is results_page.tabs
    assert results_page.sidebar_layout.itemAt(0).widget() is results_page.birds_label
    assert results_page.sidebar_layout.itemAt(1).widget() is results_page.birds_view


def test_attacking_cluster_selection_uses_team_cluster_visuals() -> None:
    attacker_color = _cluster_qcolor(1, 1)
    defender_color = _cluster_qcolor(0, 1)

    assert (attacker_color.red(), attacker_color.green(), attacker_color.blue()) == (
        _COLOR_ATTACKER_DEBUG[2],
        _COLOR_ATTACKER_DEBUG[1],
        _COLOR_ATTACKER_DEBUG[0],
    )
    assert (defender_color.red(), defender_color.green(), defender_color.blue()) == (
        _COLOR_DEFENDER_DEBUG[2],
        _COLOR_DEFENDER_DEBUG[1],
        _COLOR_DEFENDER_DEBUG[0],
    )
    assert _cluster_role_icon(1, 1) == "attacker"
    assert _cluster_role_icon(0, 1) == "defender"
    assert _cluster_role_icon(0, None) is None


def test_labeling_cursor_only_activates_over_players_when_tool_is_selected(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()

    assert labeling_page._image_cursor_shape(30.0, 40.0) is None

    labeling_page.active_role = "goalkeeper"
    assert labeling_page._image_cursor_shape(30.0, 40.0) == Qt.CursorShape.PointingHandCursor
    assert labeling_page._image_cursor_shape(300.0, 220.0) is None

    labeling_page.active_role = None
    labeling_page.phase = "attacking"
    assert labeling_page._image_cursor_shape(130.0, 40.0) == Qt.CursorShape.PointingHandCursor


def test_labeling_cursor_activates_for_pending_confirm_cancel_buttons(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()
    labeling_page.pending_action_rects = {
        "confirm": (10.0, 12.0, 14.0, 14.0),
        "cancel": (10.0, 28.0, 14.0, 14.0),
    }

    assert labeling_page._image_cursor_shape(14.0, 16.0) == Qt.CursorShape.PointingHandCursor
    assert labeling_page._image_cursor_shape(14.0, 32.0) == Qt.CursorShape.PointingHandCursor


def test_start_page_offers_json_choice_when_cache_exists(qtbot) -> None:
    cached_pairs = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (40.0, 20.0)),
        _pitch_pair(3, (20.0, 40.0)),
        _pitch_pair(4, (40.0, 40.0)),
    ]
    window = WorkflowWindow(DummySession(cached_pitch_pairs=cached_pairs))
    qtbot.addWidget(window)
    start_page = window.pages[0]
    assert "JSON homografía</b><br>" in start_page.info_label.text()
    assert "pitch_pairs_dummy.json" in start_page.info_label.text()
    assert window.session.calibration_source == "undecided"
    assert not window.start_load_json_button.isHidden()
    assert not window.start_fresh_button.isHidden()
    assert window.start_load_json_button.property("variant") == "primary"
    assert window.start_fresh_button.property("variant") == "accent-blue"
    assert window.start_fresh_button.text() == "Empezar de cero"
    assert not start_page.help_label.isHidden()
    assert window.next_button.isHidden()
    window._start_from_scratch()
    assert window.session.calibration_source == "fresh"
    assert window.current_index == 1


def test_calibration_computes_review_automatically_before_continue(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    assert not window.back_button.isHidden()
    calibration_page = window.pages[1]
    calibration_page.selections = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (200.0, 20.0)),
        _pitch_pair(3, (20.0, 180.0)),
        _pitch_pair(4, (200.0, 180.0)),
    ]
    calibration_page._recompute_review()
    calibration_page._refresh_sidebar()
    window._refresh_chrome()
    assert window.next_button.isEnabled()
    assert calibration_page.metrics_label.text() == "<b>Error</b>"
    assert not calibration_page.quality_bar.isHidden()
    assert "Listo para continuar" in calibration_page.quality_hint_label.text()
    assert "Error máximo" not in calibration_page.metrics_label.text()


def test_calibration_allows_continue_below_ten_pixel_threshold(qtbot) -> None:
    class HighErrorSession(DummySession):
        def build_calibration_review(self, pitch_pairs: list[PitchPair]) -> CalibrationReview:
            return CalibrationReview(
                reprojected_points={},
                mean_error_px=6.4,
                max_error_px=9.1,
                max_error_point_id=pitch_pairs[0].point_id if pitch_pairs else None,
            )

    window = WorkflowWindow(HighErrorSession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (200.0, 20.0)),
        _pitch_pair(3, (20.0, 180.0)),
        _pitch_pair(4, (200.0, 180.0)),
    ]
    calibration_page._recompute_review()
    calibration_page._refresh_sidebar()
    window._refresh_chrome()
    assert window.next_button.isEnabled()
    assert not calibration_page.quality_bar.isHidden()
    assert "Se recomienda reducir el error antes de continuar." in calibration_page.quality_hint_label.text()


def test_calibration_blocks_continue_above_quality_threshold(qtbot) -> None:
    class VeryHighErrorSession(DummySession):
        def build_calibration_review(self, pitch_pairs: list[PitchPair]) -> CalibrationReview:
            return CalibrationReview(
                reprojected_points={},
                mean_error_px=10.8,
                max_error_px=14.2,
                max_error_point_id=pitch_pairs[0].point_id if pitch_pairs else None,
            )

    window = WorkflowWindow(VeryHighErrorSession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (200.0, 20.0)),
        _pitch_pair(3, (20.0, 180.0)),
        _pitch_pair(4, (200.0, 180.0)),
    ]
    calibration_page._recompute_review()
    calibration_page._refresh_sidebar()
    window._refresh_chrome()
    assert not window.next_button.isEnabled()
    assert not calibration_page.quality_bar.isHidden()
    assert "bajar de 10 px" in calibration_page.quality_hint_label.text()


def test_calibration_delete_shortcut_removes_selected_point(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (200.0, 20.0)),
    ]
    calibration_page.selected_selection_index = 0
    calibration_page._delete_active_point()
    assert len(calibration_page.selections) == 1
    assert calibration_page.selected_selection_index is None


def test_calibration_requires_create_mode_for_pitch_selection(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    point_position = _pitch_reference_positions()[1]
    calibration_page._on_pitch_clicked(float(point_position[0]), float(point_position[1]))
    assert calibration_page.tool_mode == "move"
    assert calibration_page.current_point_id is None
    assert calibration_page._pitch_cursor_shape(float(point_position[0]), float(point_position[1])) is None
    calibration_page._activate_create_mode()
    assert calibration_page.tool_mode == "create"
    assert (
        calibration_page._pitch_cursor_shape(float(point_position[0]), float(point_position[1]))
        == Qt.CursorShape.PointingHandCursor
    )
    calibration_page._on_pitch_clicked(float(point_position[0]), float(point_position[1]))
    assert calibration_page.current_point_id == 1


def test_calibration_frame_points_expose_hand_cursor(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [_pitch_pair(1, (20.0, 20.0))]
    assert calibration_page._image_cursor_shape(20.0, 20.0) == Qt.CursorShape.PointingHandCursor
    assert calibration_page._image_cursor_shape(160.0, 120.0) is None


def test_calibration_create_mode_toggles_and_requires_confirmation(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    point_position = _pitch_reference_positions()[1]

    calibration_page._toggle_create_mode()
    assert calibration_page.tool_mode == "create"
    calibration_page._on_pitch_clicked(float(point_position[0]), float(point_position[1]))
    calibration_page._on_image_clicked(42.0, 84.0)
    assert calibration_page.pending_image_point == (42.0, 84.0)
    assert not calibration_page.selections

    calibration_page._confirm_pending_point()
    assert calibration_page.pending_image_point is None
    assert len(calibration_page.selections) == 1
    assert calibration_page.selections[0].point_id == 1
    assert calibration_page.selections[0].image_point == (42.0, 84.0)
    assert calibration_page.tool_mode == "create"


def test_calibration_create_mode_stays_active_on_canvas_click_and_dismisses_elsewhere(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window.show()
    window._start_from_scratch()
    calibration_page = window.pages[1]

    calibration_page._toggle_create_mode()
    assert calibration_page.tool_mode == "create"

    qtbot.mouseClick(calibration_page.pitch_view.viewport(), Qt.MouseButton.LeftButton)
    assert calibration_page.tool_mode == "create"

    qtbot.mouseClick(calibration_page.status_label, Qt.MouseButton.LeftButton)
    assert calibration_page.tool_mode == "move"


def test_labeling_page_shows_mode_buttons_and_status_table(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()

    assert labeling_page.goalkeeper_button.text() == "GK"
    assert labeling_page.referee_button.text() == "R"
    assert labeling_page.attack_button.text() == "A/D"
    assert labeling_page.goalkeeper_skip_button.text() == "→"
    assert labeling_page.referee_skip_button.text() == "→"
    assert labeling_page.role_undo_button.text() == "↶"
    assert labeling_page.role_delete_button.text() == "🗑"
    assert labeling_page.active_role is None
    assert "Guía de uso" in labeling_page.guide_label.text()
    assert "Usa <b>GK</b>" in labeling_page.guide_label.text()
    assert "Usa <b>A/D</b>" in labeling_page.guide_label.text()
    assert "Siguiente paso" in labeling_page.status_label.text()
    assert labeling_page.status_table.item(0, 0).text() == "Portero (defensor)"
    assert labeling_page.status_table.item(1, 0).text() == "Árbitro"
    assert labeling_page.status_table.item(2, 0).text() == "Ataque"
    assert labeling_page.status_table.item(3, 0).text() == "Defensa"
    assert labeling_page.status_table.item(0, 1).text() == "sin asignar"
    assert labeling_page.status_table.width() >= 310
    assert not labeling_page.attack_button.isHidden()
    assert not labeling_page.attack_button.isEnabled()
    assert labeling_page.goalkeeper_skip_button.isHidden()
    assert labeling_page.referee_skip_button.isHidden()


def test_labeling_status_text_changes_with_active_role_and_pending_player(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()

    labeling_page._select_role_mode("goalkeeper")
    assert "Rol activo" in labeling_page.status_label.text()
    assert "portero defensor" in labeling_page.status_label.text()
    assert "Guía de uso" in labeling_page.guide_label.text()

    labeling_page._on_image_clicked(30.0, 40.0)
    assert "Asignación pendiente" in labeling_page.status_label.text()
    assert "Portero" in labeling_page.status_label.text()
    assert "J0" in labeling_page.status_label.text()


def test_labeling_roles_require_confirmation_and_can_be_deleted(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()

    labeling_page._select_role_mode("goalkeeper")
    assert labeling_page.active_role == "goalkeeper"

    labeling_page._on_image_clicked(30.0, 40.0)
    assert labeling_page.pending_role == "goalkeeper"
    assert labeling_page.pending_player_index == 0
    assert labeling_page.special_roles["goalkeeper"] is None

    labeling_page._confirm_pending_role()
    assert labeling_page.pending_role is None
    assert labeling_page.special_roles["goalkeeper"] == 0
    assert labeling_page.status_table.item(0, 1).text() == "asignado"
    assert not labeling_page.role_delete_button.isHidden()
    assert labeling_page.active_role is None

    labeling_page._select_role_mode("goalkeeper")
    assert labeling_page.active_role == "goalkeeper"
    labeling_page._select_role_mode("goalkeeper")
    assert labeling_page.active_role is None

    labeling_page._delete_selected_role()
    assert labeling_page.special_roles["goalkeeper"] is None
    assert labeling_page.status_table.item(0, 1).text() == "sin asignar"


def test_labeling_attack_button_appears_only_after_gk_and_r(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    labeling_page = window.pages[2]
    labeling_page.on_enter()

    labeling_page._select_role_mode("goalkeeper")
    assert not labeling_page.goalkeeper_skip_button.isHidden()
    labeling_page._on_image_clicked(30.0, 40.0)
    labeling_page._confirm_pending_role()
    assert not labeling_page.attack_button.isEnabled()
    assert labeling_page.phase == "roles"

    labeling_page._select_role_mode("referee")
    assert not labeling_page.referee_skip_button.isHidden()
    labeling_page._omit_role("referee")
    assert labeling_page.status_table.item(1, 1).text() == "omitido"
    assert labeling_page.attack_button.isEnabled()
    assert labeling_page.phase == "roles"

    labeling_page._activate_attack_mode()
    assert labeling_page.phase == "attacking"


def test_calibration_undo_reverts_last_action(qtbot) -> None:
    window = WorkflowWindow(DummySession(cached_pitch_pairs=None))
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [_pitch_pair(1, (20.0, 20.0))]
    calibration_page.selected_selection_index = 0
    calibration_page.pitch_move_armed = True
    original_point = calibration_page.selections[0].image_point

    calibration_page._on_image_pressed(20.0, 20.0)
    calibration_page._on_image_moved(32.0, 48.0)
    calibration_page._on_image_released(32.0, 48.0)
    assert calibration_page.selections[0].image_point == (32.0, 48.0)

    calibration_page._undo_last_action()
    assert calibration_page.selections[0].image_point == original_point


def test_calibration_transition_processes_before_opening_teams(qtbot) -> None:
    session = DummySession(cached_pitch_pairs=None, processed_ready=False)
    window = WorkflowWindow(session)
    qtbot.addWidget(window)
    window._start_from_scratch()
    calibration_page = window.pages[1]
    calibration_page.selections = [
        _pitch_pair(1, (20.0, 20.0)),
        _pitch_pair(2, (200.0, 20.0)),
        _pitch_pair(3, (20.0, 180.0)),
        _pitch_pair(4, (200.0, 180.0)),
    ]
    calibration_page._recompute_review()
    calibration_page._refresh_sidebar()
    window._refresh_chrome()
    window._go_next()
    assert window.current_index == 2
    assert session.ensure_processed_calls == 1
    assert window.pages[2].title == "Equipos"
