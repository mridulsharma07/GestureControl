"""PySide6 desktop application window and background worker for Gesture Control."""

import sys

import cv2
from PySide6.QtCore import (
    QEasingCurve,
    QEvent,
    QMutex,
    QMutexLocker,
    QPoint,
    QRect,
    QRectF,
    QSize,
    Qt,
    QThread,
    QVariantAnimation,
    QWaitCondition,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QComboBox,
    QFrame,
    QGraphicsDropShadowEffect,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from gesture_engine import GestureEngine
from sound_fx import SoundFX


# ----------------------------------------------------------------------
# Design Tokens & Helpers
# ----------------------------------------------------------------------

THEMES = {
    "light": {
        "canvas": "#F5F5F7",
        "sidebar": "#ECECEE",
        "surface": "#FFFFFF",
        "surface_elevated": "#F8F8FA",
        "surface_subtle": "#E9E9EC",
        "viewfinder_bg": "#141416",
        "viewfinder_off_bg": "#E7E7EB",
        "text_primary": "#1D1D1F",
        "text_secondary": "#6E6E73",
        "border": "rgba(0, 0, 0, 0.08)",
        "border_hex": "#DCDCE0",
        "divider": "rgba(0, 0, 0, 0.07)",
        "accent": "#007AFF",
        "accent_hover": "#0066D6",
        "toggle_off": "#CFCFD4",
        "status_green": "#34C759",
        "status_amber": "#FF9F0A",
        "status_red": "#FF3B30",
        "status_gray": "#8E8E93",
        "pill_bg": "rgba(0, 0, 0, 0.045)",
    },
    "dark": {
        "canvas": "#161618",
        "sidebar": "#1C1C1F",
        "surface": "#242426",
        "surface_elevated": "#2A2A2D",
        "surface_subtle": "#2E2E32",
        "viewfinder_bg": "#0D0D0F",
        "viewfinder_off_bg": "#1D1D20",
        "text_primary": "#F5F5F7",
        "text_secondary": "#98989D",
        "border": "rgba(255, 255, 255, 0.09)",
        "border_hex": "#36363A",
        "divider": "rgba(255, 255, 255, 0.08)",
        "accent": "#0A84FF",
        "accent_hover": "#409CFF",
        "toggle_off": "#3C3C40",
        "status_green": "#30D158",
        "status_amber": "#FF9F0A",
        "status_red": "#FF453A",
        "status_gray": "#8E8E93",
        "pill_bg": "rgba(255, 255, 255, 0.07)",
    },
}

PANEL_RADIUS = 13.0
INNER_RADIUS = 9.0
CONTROL_HEIGHT = 30


def _resolve_ui_font_family():
    """Prefer SF Pro where available, falling back to native Linux/Windows UI fonts."""
    available = set(QFontDatabase.families())
    for candidate in (
        "SF Pro Text",
        "SF Pro Display",
        "SF Pro",
        "Inter",
        "Ubuntu",
        "Cantarell",
        "Segoe UI",
    ):
        if candidate in available:
            return candidate
    return QApplication.font().family()


def _supports_platform_window_blur():
    """Check whether OS-level behind-window blur is natively supported."""
    return sys.platform == "darwin"


def _lerp_color(c1, c2, t):
    """Linearly interpolate between two QColor instances."""
    t = max(0.0, min(1.0, float(t)))
    return QColor(
        int(round(c1.red() + (c2.red() - c1.red()) * t)),
        int(round(c1.green() + (c2.green() - c1.green()) * t)),
        int(round(c1.blue() + (c2.blue() - c1.blue()) * t)),
        int(round(c1.alpha() + (c2.alpha() - c1.alpha()) * t)),
    )


def _make_anim(parent, duration_ms, callback, curve=QEasingCurve.Type.OutCubic):
    """Create a reusable QVariantAnimation connected to a scalar callback."""
    anim = QVariantAnimation(parent)
    anim.setDuration(duration_ms)
    anim.setEasingCurve(curve)
    anim.valueChanged.connect(callback)
    return anim


def _start_anim(anim, current, target):
    """Retarget and start a QVariantAnimation smoothly."""
    anim.stop()
    anim.setStartValue(float(current))
    anim.setEndValue(float(target))
    anim.start()


# ----------------------------------------------------------------------
# Camera Discovery Helper
# ----------------------------------------------------------------------


def list_available_cameras():
    """Return a list of (camera_index, display_label) tuples."""
    try:
        from PySide6.QtMultimedia import QMediaDevices

        devices = QMediaDevices.videoInputs()
        if devices:
            return [
                (idx, f"{idx}: {device.description()}")
                for idx, device in enumerate(devices)
            ]
    except Exception:
        pass
    return []


# ----------------------------------------------------------------------
# Background Worker
# ----------------------------------------------------------------------


class GestureWorker(QThread):
    """Background worker thread running GestureEngine without blocking the UI."""

    frame_ready = Signal(QImage)
    state_updated = Signal(dict)
    camera_status_changed = Signal(str)

    def __init__(self, camera_index=0, parent=None):
        super().__init__(parent)
        self._mutex = QMutex()
        self._wake = QWaitCondition()

        self._running = False
        self._camera_enabled = True
        self._tracking_enabled = True
        self._volume_enabled = True
        self._track_nav_enabled = True
        self._play_pause_enabled = True
        self._camera_index = camera_index
        self._pending_camera_switch = None
        self._pending_retry = False

    def set_tracking_enabled(self, enabled):
        """Thread-safely enable or disable hand tracking."""
        with QMutexLocker(self._mutex):
            self._tracking_enabled = bool(enabled)
            self._wake.wakeAll()

    def set_volume_enabled(self, enabled):
        """Thread-safely enable or disable pinch volume control."""
        with QMutexLocker(self._mutex):
            self._volume_enabled = bool(enabled)
            self._wake.wakeAll()

    def set_track_nav_enabled(self, enabled):
        """Thread-safely enable or disable swipe track navigation."""
        with QMutexLocker(self._mutex):
            self._track_nav_enabled = bool(enabled)
            self._wake.wakeAll()

    def set_play_pause_enabled(self, enabled):
        """Thread-safely enable or disable thumbs play/pause control."""
        with QMutexLocker(self._mutex):
            self._play_pause_enabled = bool(enabled)
            self._wake.wakeAll()

    def set_camera_enabled(self, enabled):
        """Thread-safely enable or disable webcam capture."""
        with QMutexLocker(self._mutex):
            self._camera_enabled = bool(enabled)
            if enabled:
                self._pending_retry = True
            self._wake.wakeAll()

    def set_camera_index(self, index):
        """Thread-safely request switching to another webcam index."""
        with QMutexLocker(self._mutex):
            self._camera_index = int(index)
            self._pending_camera_switch = int(index)
            self._pending_retry = True
            self._wake.wakeAll()

    def retry_camera(self):
        """Thread-safely retry opening the selected camera device."""
        with QMutexLocker(self._mutex):
            self._pending_retry = True
            self._wake.wakeAll()

    def stop(self):
        """Stop the worker loop and wait until resources are released."""
        with QMutexLocker(self._mutex):
            self._running = False
            self._wake.wakeAll()
        if self.isRunning():
            self.wait()

    @staticmethod
    def _bgr_to_qimage(frame):
        """Convert an OpenCV BGR ndarray into an independent RGB QImage."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        bytes_per_line = channels * width
        return QImage(
            rgb.data,
            width,
            height,
            bytes_per_line,
            QImage.Format.Format_RGB888,
        ).copy()

    def run(self):
        """Own GestureEngine in this thread and process frames continuously."""
        with QMutexLocker(self._mutex):
            self._running = True
            initial_index = self._camera_index
            initial_camera_enabled = self._camera_enabled
            initial_tracking_enabled = self._tracking_enabled
            initial_volume_enabled = self._volume_enabled
            initial_track_nav_enabled = self._track_nav_enabled
            initial_play_pause_enabled = self._play_pause_enabled
            self._pending_camera_switch = None
            self._pending_retry = False

        engine = GestureEngine(
            camera_index=initial_index,
            open_camera=initial_camera_enabled,
        )
        engine.camera_enabled = initial_camera_enabled
        engine.tracking_enabled = initial_tracking_enabled
        engine.volume_enabled = initial_volume_enabled
        engine.track_nav_enabled = initial_track_nav_enabled
        engine.play_pause_enabled = initial_play_pause_enabled

        last_camera_status = None
        paused_camera_emitted = False
        unavailable_waiting = False

        try:
            while True:
                with QMutexLocker(self._mutex):
                    if not self._running:
                        break

                    camera_enabled = self._camera_enabled
                    tracking_enabled = self._tracking_enabled
                    volume_enabled = self._volume_enabled
                    track_nav_enabled = self._track_nav_enabled
                    play_pause_enabled = self._play_pause_enabled
                    pending_switch = self._pending_camera_switch
                    pending_retry = self._pending_retry
                    self._pending_camera_switch = None
                    self._pending_retry = False

                    if not camera_enabled and paused_camera_emitted and not pending_retry:
                        self._wake.wait(self._mutex, 250)
                        continue

                    if (
                        camera_enabled
                        and unavailable_waiting
                        and not pending_retry
                        and pending_switch is None
                    ):
                        self._wake.wait(self._mutex, 250)
                        continue

                # Sync flags to the engine safely inside this owning thread
                engine.tracking_enabled = tracking_enabled
                engine.camera_enabled = camera_enabled
                engine.volume_enabled = volume_enabled
                engine.track_nav_enabled = track_nav_enabled
                engine.play_pause_enabled = play_pause_enabled

                if pending_switch is not None:
                    engine.release_camera()
                    engine.camera_index = pending_switch
                    unavailable_waiting = False

                if pending_retry and camera_enabled:
                    engine.release_camera()
                    engine.open_camera()
                    unavailable_waiting = False
                    paused_camera_emitted = False

                if not camera_enabled:
                    _, state = engine.process_frame()
                    if last_camera_status != "Camera Off":
                        last_camera_status = "Camera Off"
                        self.camera_status_changed.emit("Camera Off")
                    self.state_updated.emit(state)
                    paused_camera_emitted = True
                    unavailable_waiting = False
                    continue

                paused_camera_emitted = False
                annotated_frame, state = engine.process_frame()

                if annotated_frame is None:
                    if last_camera_status != "Camera Unavailable":
                        last_camera_status = "Camera Unavailable"
                        self.camera_status_changed.emit("Camera Unavailable")
                    self.state_updated.emit(state)
                    unavailable_waiting = True
                    continue

                unavailable_waiting = False
                if last_camera_status != "Camera On":
                    last_camera_status = "Camera On"
                    self.camera_status_changed.emit("Camera On")

                qimg = self._bgr_to_qimage(annotated_frame)
                self.frame_ready.emit(qimg)
                self.state_updated.emit(state)

                self.msleep(10)
        finally:
            engine.release()


# ----------------------------------------------------------------------
# Custom Apple-Inspired Widgets & Surfaces
# ----------------------------------------------------------------------


class ToggleSwitch(QAbstractButton):
    """macOS-style pill toggle switch with spring-like thumb motion and scale feedback."""

    def __init__(self, parent=None, checked=True):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setFixedSize(46, 26)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._accent = QColor("#007AFF")
        self._off_color = QColor("#CFCFD4")

        self._slide_t = 1.0 if checked else 0.0
        self._hover_t = 0.0
        self._press_t = 0.0
        self._spring_t = 0.0

        # OutBack curve creates a refined macOS spring-like settle on the thumb
        self._slide_anim = _make_anim(
            self, 210, self._set_slide, QEasingCurve.Type.OutBack
        )
        self._hover_anim = _make_anim(self, 130, self._set_hover)
        self._press_anim = _make_anim(self, 90, self._set_press)
        self._spring_anim = _make_anim(
            self, 220, self._set_spring, QEasingCurve.Type.OutCubic
        )

        self.toggled.connect(self._on_toggled_animate)

    def _set_slide(self, v):
        self._slide_t = float(v)
        self.update()

    def _set_hover(self, v):
        self._hover_t = float(v)
        self.update()

    def _set_press(self, v):
        self._press_t = float(v)
        self.update()

    def _set_spring(self, v):
        self._spring_t = float(v)
        self.update()

    def _on_toggled_animate(self, checked):
        _start_anim(self._slide_anim, self._slide_t, 1.0 if checked else 0.0)
        _start_anim(self._spring_anim, 1.0, 0.0)

    def set_theme_colors(self, accent_hex, off_hex):
        self._accent = QColor(accent_hex)
        self._off_color = QColor(off_hex)
        self.update()

    def enterEvent(self, event):
        if self.isEnabled():
            _start_anim(self._hover_anim, self._hover_t, 1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 0.0)
        _start_anim(self._press_anim, self._press_t, 0.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            _start_anim(self._press_anim, self._press_t, 1.0)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        _start_anim(self._press_anim, self._press_t, 0.0)
        super().mouseReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QEvent.Type.EnabledChange:
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if self.isEnabled()
                else Qt.CursorShape.ArrowCursor
            )
            if not self.isEnabled():
                self._hover_t = 0.0
                self._press_t = 0.0
            self.update()
        super().changeEvent(event)

    def sizeHint(self):
        return QSize(46, 26)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        track_rect = QRectF(2.0, 2.0, 42.0, 22.0)
        clamped_t = max(0.0, min(1.0, self._slide_t))

        # Gentle, restrained active-state highlight
        if self.isEnabled() and clamped_t > 0.02:
            highlight = QColor(self._accent)
            highlight.setAlpha(int(round((14 + 10 * self._hover_t) * clamped_t)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(highlight)
            painter.drawRoundedRect(
                track_rect.adjusted(-1.5, -1.5, 1.5, 1.5), 12.5, 12.5
            )

        track_col = _lerp_color(self._off_color, self._accent, clamped_t)
        if self.isEnabled() and self._hover_t > 0.0:
            track_col = _lerp_color(
                track_col, QColor(255, 255, 255), 0.07 * self._hover_t
            )
        if not self.isEnabled():
            track_col.setAlpha(105)

        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(track_col)
        painter.drawRoundedRect(track_rect, 11.0, 11.0)

        # Spring-animated thumb with subtle scale/elongation feedback
        base_d = 18.0
        scale = 1.0 + 0.05 * self._spring_t + 0.025 * self._hover_t
        stretch_x = 3.0 * self._press_t
        knob_w = base_d * scale + stretch_x
        knob_h = base_d * scale

        min_x = track_rect.left() + 2.0
        max_x = track_rect.right() - base_d - 2.0
        center_x = min_x + (max_x - min_x) * self._slide_t + base_d * 0.5
        knob_x = max(
            min_x - 0.5,
            min(track_rect.right() - 1.5 - knob_w, center_x - knob_w * 0.5),
        )
        knob_y = track_rect.center().y() - knob_h * 0.5

        if self.isEnabled():
            painter.setBrush(QColor(0, 0, 0, 28))
            painter.drawRoundedRect(
                QRectF(knob_x, knob_y + 1.0, knob_w, knob_h),
                knob_h * 0.5,
                knob_h * 0.5,
            )

        knob_col = QColor(255, 255, 255, 255 if self.isEnabled() else 195)
        painter.setBrush(knob_col)
        painter.drawRoundedRect(
            QRectF(knob_x, knob_y, knob_w, knob_h),
            knob_h * 0.5,
            knob_h * 0.5,
        )


class StatusDot(QWidget):
    """Small crisp circular indicator dot."""

    def __init__(self, color="#8E8E93", size=7, parent=None):
        super().__init__(parent)
        self._color = QColor(color)
        self._size = size
        self.setFixedSize(size, size)

    def set_color(self, color_hex):
        self._color = QColor(color_hex)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._color)
        painter.drawEllipse(QRectF(0, 0, self._size, self._size))


class WindowShell(QWidget):
    """Cohesive window canvas with integrated top toolbar divider and theme interpolation."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Canvas")
        self._theme_t = 0.0
        self._toolbar_bottom = 52

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def set_toolbar_bottom(self, y):
        if y != self._toolbar_bottom:
            self._toolbar_bottom = int(y)
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        rect = QRectF(self.rect())

        # Layer 0: Base desktop window material
        canvas_col = _lerp_color(
            QColor(THEMES["light"]["canvas"]),
            QColor(THEMES["dark"]["canvas"]),
            self._theme_t,
        )
        painter.fillRect(rect, canvas_col)

        # Integrated top toolbar band (macOS unified titlebar feel, not a floating white box)
        toolbar_rect = QRectF(0, 0, rect.width(), self._toolbar_bottom)
        toolbar_col = _lerp_color(
            QColor(255, 255, 255, 165),
            QColor(30, 30, 33, 210),
            self._theme_t,
        )
        painter.fillRect(toolbar_rect, toolbar_col)

        divider_col = _lerp_color(
            QColor(0, 0, 0, 18),
            QColor(255, 255, 255, 20),
            self._theme_t,
        )
        painter.setPen(QPen(divider_col, 1.0))
        painter.drawLine(0, self._toolbar_bottom, int(rect.width()), self._toolbar_bottom)


class SidebarPanel(QFrame):
    """Cohesive left control sidebar layer separating controls from the media stage."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(332)
        self.setAutoFillBackground(False)
        self._theme_t = 0.0

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = _lerp_color(QColor(238, 238, 241, 215), QColor(28, 28, 31, 225), self._theme_t)
        border = _lerp_color(QColor(0, 0, 0, 16), QColor(255, 255, 255, 18), self._theme_t)

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, 15.0, 15.0)


class MasterTrackingCard(QFrame):
    """Floating primary translucent control card for Master Hand Tracking."""

    toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("MasterTrackingCard")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAutoFillBackground(False)

        self._theme = "light"
        self._theme_t = 0.0
        self._active = True
        self._pressed = False

        self._active_t = 1.0
        self._hover_t = 0.0
        self._press_t = 0.0

        self._active_anim = _make_anim(self, 180, self._set_active_t)
        self._hover_anim = _make_anim(self, 150, self._set_hover_t)
        self._press_anim = _make_anim(self, 95, self._set_press_t)

        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(18)
        self._shadow.setOffset(0, 3)
        self._shadow.setColor(QColor(0, 0, 0, 16))
        self.setGraphicsEffect(self._shadow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 13, 14, 13)
        layout.setSpacing(9)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        self.title_label = QLabel("Hand Tracking")
        self.title_label.setObjectName("SectionTitle")
        self.subtitle_label = QLabel("Master gesture recognition")
        self.subtitle_label.setObjectName("SecondaryText")
        title_col.addWidget(self.title_label)
        title_col.addWidget(self.subtitle_label)
        top_row.addLayout(title_col)
        top_row.addStretch(1)

        self.toggle = ToggleSwitch(checked=True)
        self.toggle.toggled.connect(self._on_toggle_changed)
        top_row.addWidget(self.toggle)
        layout.addLayout(top_row)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        self.state_pill = AnimatedStatusPill(radius=10.5)
        pill_layout = QHBoxLayout(self.state_pill)
        pill_layout.setContentsMargins(8, 0, 9, 0)
        pill_layout.setSpacing(5)
        self.state_dot = StatusDot("#34C759", size=7)
        self.state_label = QLabel("ON")
        self.state_label.setObjectName("PillText")
        pill_layout.addWidget(self.state_dot)
        pill_layout.addWidget(self.state_label)
        bottom_row.addWidget(self.state_pill)

        self.detail_label = QLabel("Tracking active")
        self.detail_label.setObjectName("SecondaryText")
        bottom_row.addWidget(self.detail_label)
        bottom_row.addStretch(1)

        layout.addLayout(bottom_row)
        self._sync_labels()

    def _set_active_t(self, v):
        self._active_t = float(v)
        self._sync_shadow()
        self.update()

    def _set_hover_t(self, v):
        self._hover_t = float(v)
        self._sync_shadow()
        self.update()

    def _set_press_t(self, v):
        self._press_t = float(v)
        self._sync_shadow()
        self.update()

    def _sync_shadow(self):
        base_blur = 16.0 + 4.0 * self._theme_t
        self._shadow.setBlurRadius(base_blur + 6.0 * self._hover_t + 2.0 * self._active_t)
        self._shadow.setOffset(0, 2.5 + 1.5 * self._hover_t - 0.5 * self._press_t)
        alpha = int(round((15 + 48 * self._theme_t) + 4 * self._hover_t))
        self._shadow.setColor(QColor(0, 0, 0, alpha))

    def is_checked(self):
        return self.toggle.isChecked()

    def set_checked(self, checked):
        self.toggle.setChecked(bool(checked))

    def _on_toggle_changed(self, checked):
        self._active = bool(checked)
        self._sync_labels()
        _start_anim(self._active_anim, self._active_t, 1.0 if checked else 0.0)
        self.toggled.emit(self._active)

    def _sync_labels(self):
        palette = THEMES[self._theme]
        if self._active:
            self.state_label.setText("ON")
            self.detail_label.setText("Tracking active")
            self.state_dot.set_color(palette["status_green"])
            self.state_pill.trigger_pulse("ON")
        else:
            self.state_label.setText("OFF")
            self.detail_label.setText("Tracking paused")
            self.state_dot.set_color(palette["status_gray"])
            self.state_pill.trigger_pulse("OFF")

    def set_theme_progress(self, t, theme_name):
        self._theme = theme_name
        self._theme_t = float(t)
        palette = THEMES[theme_name]
        accent = _lerp_color(
            QColor(THEMES["light"]["accent"]),
            QColor(THEMES["dark"]["accent"]),
            self._theme_t,
        )
        off_col = _lerp_color(
            QColor(THEMES["light"]["toggle_off"]),
            QColor(THEMES["dark"]["toggle_off"]),
            self._theme_t,
        )
        self.toggle.set_theme_colors(accent.name(), off_col.name())
        self.state_pill.set_theme_progress(self._theme_t)
        self._sync_shadow()
        self.state_dot.set_color(
            palette["status_green"] if self._active else palette["status_gray"]
        )
        self.update()

    def enterEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._pressed = False
        _start_anim(self._hover_anim, self._hover_t, 0.0)
        _start_anim(self._press_anim, self._press_t, 0.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if child is not self.toggle:
                self._pressed = True
                _start_anim(self._press_anim, self._press_t, 1.0)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            self._pressed = False
            _start_anim(self._press_anim, self._press_t, 0.0)
            if self.rect().contains(event.position().toPoint()):
                child = self.childAt(event.position().toPoint())
                if child is not self.toggle:
                    self.toggle.toggle()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        rect.translate(0.0, -0.7 * self._hover_t + 0.7 * self._press_t)

        # Translucent elevated surface — calm neutral in off state, subtle blue tint when active
        off_bg = _lerp_color(QColor(255, 255, 255, 212), QColor(38, 38, 41, 224), self._theme_t)
        on_bg = _lerp_color(QColor(255, 255, 255, 242), QColor(42, 46, 54, 236), self._theme_t)
        hover_bg = _lerp_color(QColor(255, 255, 255, 252), QColor(50, 54, 63, 242), self._theme_t)
        press_bg = _lerp_color(QColor(244, 245, 248, 240), QColor(34, 36, 40, 235), self._theme_t)

        border_off = _lerp_color(QColor(0, 0, 0, 18), QColor(255, 255, 255, 24), self._theme_t)
        border_on = _lerp_color(QColor(0, 122, 255, 72), QColor(10, 132, 255, 86), self._theme_t)
        border_hover = _lerp_color(QColor(0, 122, 255, 110), QColor(10, 132, 255, 125), self._theme_t)
        specular = _lerp_color(QColor(255, 255, 255, 220), QColor(255, 255, 255, 24), self._theme_t)

        bg = _lerp_color(off_bg, on_bg, self._active_t)
        if self._hover_t > 0.0:
            bg = _lerp_color(bg, hover_bg, self._hover_t * 0.65)
        if self._press_t > 0.0:
            bg = _lerp_color(bg, press_bg, self._press_t * 0.55)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, PANEL_RADIUS, PANEL_RADIUS)
        painter.save()
        painter.setClipPath(clip_path)
        painter.fillPath(clip_path, bg)
        painter.setPen(QPen(specular, 1.0))
        painter.drawLine(
            int(rect.left() + PANEL_RADIUS),
            int(rect.top() + 1),
            int(rect.right() - PANEL_RADIUS),
            int(rect.top() + 1),
        )
        painter.restore()

        border_col = _lerp_color(border_off, border_on, self._active_t)
        if self._hover_t > 0.0:
            border_col = _lerp_color(border_col, border_hover, self._hover_t * 0.5)
        painter.setPen(QPen(border_col, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, PANEL_RADIUS, PANEL_RADIUS)


class GroupedSettingsPanel(QFrame):
    """Unified macOS System-Settings-style grouped surface containing Feature Controls and Live Output."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAutoFillBackground(False)
        self._theme_t = 0.0
        self._hover_t = 0.0

        self._hover_anim = _make_anim(self, 160, self._set_hover)

    def _set_hover(self, v):
        self._hover_t = float(v)
        self.update()

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def enterEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 0.0)
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        bg = _lerp_color(QColor(255, 255, 255, 218), QColor(36, 36, 38, 232), self._theme_t)
        border = _lerp_color(QColor(0, 0, 0, 18), QColor(255, 255, 255, 22), self._theme_t)
        border_hover = _lerp_color(QColor(0, 0, 0, 28), QColor(255, 255, 255, 34), self._theme_t)
        border = _lerp_color(border, border_hover, self._hover_t)

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, PANEL_RADIUS, PANEL_RADIUS)


class FeatureRowFrame(QFrame):
    """Subtle interactive row inside GroupedSettingsPanel with hover and dim transitions."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FeatureRow")
        self.setAutoFillBackground(False)
        self._theme_t = 0.0
        self._hover_t = 0.0
        self._enabled_t = 1.0

        self._hover_anim = _make_anim(self, 135, self._set_hover)
        self._enabled_anim = _make_anim(self, 180, self._set_enabled_t)

    def _set_hover(self, v):
        self._hover_t = float(v)
        self.update()

    def _set_enabled_t(self, v):
        self._enabled_t = float(v)
        self.update()

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def set_dimmed(self, dimmed):
        _start_anim(self._enabled_anim, self._enabled_t, 0.0 if dimmed else 1.0)

    def enterEvent(self, event):
        if self.isEnabled():
            _start_anim(self._hover_anim, self._hover_t, 1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 0.0)
        super().leaveEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        base_bg = _lerp_color(QColor(245, 245, 248, 210), QColor(44, 44, 48, 200), self._theme_t)
        hover_bg = _lerp_color(QColor(238, 240, 245, 235), QColor(54, 54, 59, 225), self._theme_t)
        dim_bg = _lerp_color(QColor(245, 245, 247, 110), QColor(36, 36, 40, 115), self._theme_t)

        base_border = _lerp_color(QColor(0, 0, 0, 12), QColor(255, 255, 255, 14), self._theme_t)
        hover_border = _lerp_color(QColor(0, 122, 255, 48), QColor(10, 132, 255, 62), self._theme_t)
        dim_border = _lerp_color(QColor(0, 0, 0, 6), QColor(255, 255, 255, 8), self._theme_t)

        active_bg = _lerp_color(base_bg, hover_bg, self._hover_t)
        active_border = _lerp_color(base_border, hover_border, self._hover_t)
        bg = _lerp_color(dim_bg, active_bg, self._enabled_t)
        border = _lerp_color(dim_border, active_border, self._enabled_t)

        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, INNER_RADIUS, INNER_RADIUS)


class AnimatedStatusPill(QFrame):
    """Restrained status pill with subtle pulse feedback on state transitions."""

    def __init__(self, parent=None, radius=11.0, overlay=False):
        super().__init__(parent)
        self.setObjectName("StatusPill")
        self.setAutoFillBackground(False)
        self.setFixedHeight(23)
        self._theme_t = 0.0
        self._radius = radius
        self._overlay = overlay
        self._pulse_t = 0.0
        self._last_signature = None
        self._backdrop_blur = None

        self._pulse_anim = _make_anim(self, 210, self._set_pulse)

    def _set_pulse(self, v):
        self._pulse_t = float(v)
        self.update()

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def set_backdrop_blur(self, image):
        """Accept a pre-blurred live backdrop QImage for frosted glass overlays."""
        self._backdrop_blur = image
        self.update()

    def trigger_pulse(self, signature=None):
        """Animate a subtle highlight pulse when status changes."""
        if signature is not None and signature == self._last_signature:
            return
        self._last_signature = signature
        _start_anim(self._pulse_anim, 1.0, 0.0)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        clip = QPainterPath()
        clip.addRoundedRect(rect, self._radius, self._radius)

        if self._overlay:
            painter.save()
            painter.setClipPath(clip)
            if self._backdrop_blur is not None and not self._backdrop_blur.isNull():
                painter.drawImage(self.rect(), self._backdrop_blur)
                tint = QColor(24, 24, 28, 138)
            else:
                tint = _lerp_color(QColor(255, 255, 255, 205), QColor(34, 34, 38, 205), self._theme_t)
            pulse_tint = QColor(10, 132, 255, 36)
            tint = _lerp_color(tint, pulse_tint, self._pulse_t * 0.45)
            painter.fillRect(rect, tint)
            painter.restore()

            if self._backdrop_blur is not None and not self._backdrop_blur.isNull():
                border = QColor(255, 255, 255, 42)
            else:
                border = _lerp_color(QColor(0, 0, 0, 22), QColor(255, 255, 255, 28), self._theme_t)
            painter.setPen(QPen(border, 1.0))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(rect, self._radius, self._radius)
            return

        base_bg = _lerp_color(QColor(0, 0, 0, 11), QColor(255, 255, 255, 16), self._theme_t)
        pulse_bg = _lerp_color(QColor(0, 122, 255, 24), QColor(10, 132, 255, 32), self._theme_t)
        base_border = _lerp_color(QColor(0, 0, 0, 14), QColor(255, 255, 255, 20), self._theme_t)
        pulse_border = _lerp_color(QColor(0, 122, 255, 70), QColor(10, 132, 255, 90), self._theme_t)

        bg = _lerp_color(base_bg, pulse_bg, self._pulse_t)
        border = _lerp_color(base_border, pulse_border, self._pulse_t)
        painter.setPen(QPen(border, 1.0))
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, self._radius, self._radius)


class AnimatedButton(QPushButton):
    """Consistent-height native button with smooth hover and pressed transitions."""

    def __init__(self, text="", parent=None):
        super().__init__(text, parent)
        self._theme_t = 0.0
        self._hover_t = 0.0
        self._press_t = 0.0
        self.setAutoFillBackground(False)

        self._hover_anim = _make_anim(self, 135, self._set_hover)
        self._press_anim = _make_anim(self, 90, self._set_press)

    def _set_hover(self, v):
        self._hover_t = float(v)
        self.update()

    def _set_press(self, v):
        self._press_t = float(v)
        self.update()

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.update()

    def enterEvent(self, event):
        if self.isEnabled():
            _start_anim(self._hover_anim, self._hover_t, 1.0)
        super().enterEvent(event)

    def leaveEvent(self, event):
        _start_anim(self._hover_anim, self._hover_t, 0.0)
        _start_anim(self._press_anim, self._press_t, 0.0)
        super().leaveEvent(event)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.isEnabled():
            _start_anim(self._press_anim, self._press_t, 1.0)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        _start_anim(self._press_anim, self._press_t, 0.0)
        super().mouseReleaseEvent(event)

    def sizeHint(self):
        base = super().sizeHint()
        if self.icon().isNull() and self.text():
            is_seg = self.objectName() == "SegmentButton"
            pad = 24 if is_seg else 28
            h = 24 if is_seg else CONTROL_HEIGHT
            fm = self.fontMetrics()
            return QSize(
                max(base.width(), fm.horizontalAdvance(self.text()) + pad),
                h,
            )
        return base

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        is_segment = self.objectName() == "SegmentButton"
        radius = 6.0 if is_segment else 8.0

        if is_segment:
            if self.isChecked():
                base_bg = _lerp_color(QColor(255, 255, 255, 240), QColor(58, 58, 62, 240), self._theme_t)
                border = _lerp_color(QColor(0, 0, 0, 16), QColor(255, 255, 255, 28), self._theme_t)
            else:
                base_bg = QColor(0, 0, 0, 0)
                border = QColor(0, 0, 0, 0)
            hover_bg = _lerp_color(QColor(0, 0, 0, 9), QColor(255, 255, 255, 14), self._theme_t)
            press_bg = _lerp_color(QColor(0, 0, 0, 15), QColor(255, 255, 255, 8), self._theme_t)
            text_col = (
                _lerp_color(QColor("#1D1D1F"), QColor("#F5F5F7"), self._theme_t)
                if self.isChecked()
                else _lerp_color(QColor("#6E6E73"), QColor("#98989D"), self._theme_t)
            )
        else:
            base_bg = _lerp_color(QColor(255, 255, 255, 225), QColor(44, 44, 48, 220), self._theme_t)
            hover_bg = _lerp_color(QColor(255, 255, 255, 250), QColor(54, 54, 59, 235), self._theme_t)
            press_bg = _lerp_color(QColor(235, 235, 240, 235), QColor(36, 36, 40, 235), self._theme_t)
            border = _lerp_color(QColor(0, 0, 0, 20), QColor(255, 255, 255, 24), self._theme_t)
            hover_border = _lerp_color(QColor(0, 122, 255, 95), QColor(10, 132, 255, 110), self._theme_t)
            if self._hover_t > 0.0:
                border = _lerp_color(border, hover_border, self._hover_t * 0.65)
            text_col = _lerp_color(QColor("#1D1D1F"), QColor("#F5F5F7"), self._theme_t)

        bg = _lerp_color(base_bg, hover_bg, self._hover_t)
        bg = _lerp_color(bg, press_bg, self._press_t)

        painter.setPen(QPen(border, 1.0) if border.alpha() > 0 else Qt.PenStyle.NoPen)
        painter.setBrush(bg)
        painter.drawRoundedRect(rect, radius, radius)

        if not self.icon().isNull():
            icon_size = self.iconSize()
            if icon_size.isEmpty():
                icon_size = QSize(16, 16)
            pix = self.icon().pixmap(icon_size)
            ix = (self.width() - pix.width()) // 2
            iy = (self.height() - pix.height()) // 2
            painter.drawPixmap(ix, iy, pix)
        elif self.text():
            painter.setPen(text_col)
            font = QFont(self.font())
            font.setPixelSize(12)
            font.setWeight(
                QFont.Weight.Medium if (not is_segment or self.isChecked()) else QFont.Weight.Normal
            )
            painter.setFont(font)
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, self.text())


class CameraViewfinder(QWidget):
    """Integrated 16:10 rounded camera stage with frosted-glass status overlay."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._image = None
        self._placeholder_title = "Starting camera..."
        self._placeholder_subtitle = "Initializing video stream"
        self._theme_t = 0.0

        self.setMinimumSize(460, 288)
        self.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )

        # Soft ambient shadow around the integrated stage frame
        self._shadow = QGraphicsDropShadowEffect(self)
        self._shadow.setBlurRadius(24)
        self._shadow.setOffset(0, 4)
        self._shadow.setColor(QColor(0, 0, 0, 24))
        self.setGraphicsEffect(self._shadow)

        # Floating frosted-glass status overlay anchored to the 16:10 frame corner
        self.status_overlay = AnimatedStatusPill(self, radius=11.5, overlay=True)
        overlay_layout = QHBoxLayout(self.status_overlay)
        overlay_layout.setContentsMargins(10, 0, 11, 0)
        overlay_layout.setSpacing(6)
        self.status_dot = StatusDot("#34C759", size=7)
        self.status_label = QLabel("Camera On")
        self.status_label.setObjectName("OverlayPillText")
        overlay_layout.addWidget(self.status_dot)
        overlay_layout.addWidget(self.status_label)
        self.status_overlay.adjustSize()

    def set_theme_progress(self, t):
        self._theme_t = float(t)
        self.status_overlay.set_theme_progress(self._theme_t)
        self._shadow.setColor(QColor(0, 0, 0, int(round(24 + 52 * self._theme_t))))
        self._sync_overlay_text_color()
        self.update()

    def _sync_overlay_text_color(self):
        if self._image is not None and not self._image.isNull():
            self.status_label.setStyleSheet("color: #F5F5F7; font-size: 11.5px; font-weight: 500;")
        else:
            col = _lerp_color(QColor("#1D1D1F"), QColor("#F5F5F7"), self._theme_t)
            self.status_label.setStyleSheet(
                f"color: {col.name()}; font-size: 11.5px; font-weight: 500;"
            )

    def set_frame(self, image):
        self._image = image
        self._sync_overlay_text_color()
        self._position_overlay()
        self.update()

    def clear_frame(self, title, subtitle=""):
        self._image = None
        self._placeholder_title = title
        self._placeholder_subtitle = subtitle
        self.status_overlay.set_backdrop_blur(None)
        self._sync_overlay_text_color()
        self._position_overlay()
        self.update()

    def _aspect_rect(self):
        """Return the largest 16:10 rectangle centered in the widget."""
        avail_w = max(1, self.width() - 4)
        avail_h = max(1, self.height() - 4)
        target_ratio = 16.0 / 10.0

        if avail_w / avail_h > target_ratio:
            rect_h = avail_h
            rect_w = rect_h * target_ratio
        else:
            rect_w = avail_w
            rect_h = rect_w / target_ratio

        x = (self.width() - rect_w) / 2.0
        y = (self.height() - rect_h) / 2.0
        return QRectF(x, y, rect_w, rect_h)

    def _position_overlay(self):
        rect = self._aspect_rect()
        self.status_overlay.adjustSize()
        self.status_overlay.move(
            int(round(rect.left() + 12)),
            int(round(rect.top() + 12)),
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_overlay()

    def _update_overlay_blur(self, scaled_image, draw_x, draw_y):
        """Compute fast optical blur of live camera pixels behind the floating pill."""
        pill_rect = self.status_overlay.geometry()
        img_x = int(round(pill_rect.x() - draw_x))
        img_y = int(round(pill_rect.y() - draw_y))
        crop_rect = QRect(img_x, img_y, pill_rect.width(), pill_rect.height()).intersected(
            scaled_image.rect()
        )
        if crop_rect.width() < 4 or crop_rect.height() < 4:
            self.status_overlay.set_backdrop_blur(None)
            return

        crop = scaled_image.copy(crop_rect)
        # Two-pass downscale/upscale yields smooth optical blur in <0.2ms
        tiny = crop.scaled(
            max(4, crop.width() // 7),
            max(4, crop.height() // 7),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        blurred = tiny.scaled(
            pill_rect.size(),
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.status_overlay.set_backdrop_blur(blurred)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        rect = self._aspect_rect()
        radius = PANEL_RADIUS

        bg_active = _lerp_color(QColor("#141416"), QColor("#0D0D0F"), self._theme_t)
        bg_placeholder = _lerp_color(QColor("#E7E7EB"), QColor("#1D1D20"), self._theme_t)
        text_primary = _lerp_color(QColor("#1D1D1F"), QColor("#F5F5F7"), self._theme_t)
        text_secondary = _lerp_color(QColor("#6E6E73"), QColor("#98989D"), self._theme_t)
        border_col = _lerp_color(QColor(0, 0, 0, 22), QColor(255, 255, 255, 24), self._theme_t)
        inner_specular = QColor(255, 255, 255, 30 if self._image is not None else 90)

        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, radius, radius)

        painter.save()
        painter.setClipPath(clip_path)

        if self._image is not None and not self._image.isNull():
            painter.fillRect(rect, bg_active)
            scaled = self._image.scaled(
                rect.size().toSize(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            draw_x = rect.x() + (rect.width() - scaled.width()) / 2.0
            draw_y = rect.y() + (rect.height() - scaled.height()) / 2.0
            painter.drawImage(int(draw_x), int(draw_y), scaled)
            self._update_overlay_blur(scaled, draw_x, draw_y)
        else:
            painter.fillRect(rect, bg_placeholder)

            # Minimal geometric camera icon (1.5px stroke matching UI icons)
            icon_w, icon_h = 32.0, 22.0
            cx = rect.center().x()
            cy = rect.center().y() - 20.0
            icon_pen = QPen(text_secondary, 1.5)
            icon_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            icon_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(icon_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRoundedRect(
                QRectF(cx - icon_w / 2.0, cy - icon_h / 2.0, icon_w, icon_h),
                5.0,
                5.0,
            )
            painter.drawEllipse(QRectF(cx - 5.0, cy - 5.0, 10.0, 10.0))

            title_font = QFont(self.font())
            title_font.setPixelSize(15)
            title_font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(title_font)
            painter.setPen(text_primary)
            painter.drawText(
                QRectF(rect.x() + 24, cy + 18, rect.width() - 48, 24),
                Qt.AlignmentFlag.AlignCenter,
                self._placeholder_title,
            )

            if self._placeholder_subtitle:
                sub_font = QFont(self.font())
                sub_font.setPixelSize(12)
                sub_font.setWeight(QFont.Weight.Normal)
                painter.setFont(sub_font)
                painter.setPen(text_secondary)
                painter.drawText(
                    QRectF(rect.x() + 24, cy + 42, rect.width() - 48, 22),
                    Qt.AlignmentFlag.AlignCenter,
                    self._placeholder_subtitle,
                )

        # Delicate top inner highlight for crisp frame treatment
        painter.setPen(QPen(inner_specular, 1.0))
        painter.drawLine(
            int(rect.left() + radius),
            int(rect.top() + 1),
            int(rect.right() - radius),
            int(rect.top() + 1),
        )
        painter.restore()

        painter.setPen(QPen(border_col, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, radius, radius)


def _create_speaker_icon(color_hex, muted=False):
    """Render a minimal crisp 16x16 speaker icon with 1.5px stroke weight."""
    pixmap = QPixmap(16, 16)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color_hex), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    cone = QPainterPath()
    cone.moveTo(2.5, 6.2)
    cone.lineTo(5.2, 6.2)
    cone.lineTo(8.8, 3.3)
    cone.lineTo(8.8, 12.7)
    cone.lineTo(5.2, 9.8)
    cone.lineTo(2.5, 9.8)
    cone.closeSubpath()
    painter.drawPath(cone)

    if muted:
        painter.drawLine(QPoint(11, 6), QPoint(14, 10))
        painter.drawLine(QPoint(14, 6), QPoint(11, 10))
    else:
        painter.drawArc(9, 4, 4, 8, -55 * 16, 110 * 16)
        painter.drawArc(10, 2, 5, 12, -55 * 16, 110 * 16)

    painter.end()
    return QIcon(pixmap)


# ----------------------------------------------------------------------
# Main Window
# ----------------------------------------------------------------------


class MainWindow(QMainWindow):
    """Two-pane Gesture Control desktop window with Light and Dark themes."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Gesture Control")
        self.resize(1040, 670)
        self.setMinimumSize(880, 620)

        self._font_family = _resolve_ui_font_family()
        self._native_blur_supported = _supports_platform_window_blur()
        self._theme = "light"
        self._theme_t = 0.0
        self._sound_muted = False
        self._camera_status = "Camera On"
        self._media_action_text = "Idle"
        self._target_volume = None
        self.sound_fx = SoundFX(parent=self, muted=self._sound_muted)

        self._theme_anim = _make_anim(self, 190, self._on_theme_step)
        self._volume_anim = _make_anim(self, 110, self._on_volume_step)

        self._build_ui()
        self._apply_theme("light", animate=False)

        # Background camera & gesture worker
        initial_cam = self._selected_camera_index()
        self.worker = GestureWorker(camera_index=initial_cam, parent=self)
        self.worker.frame_ready.connect(self._on_frame_ready)
        self.worker.state_updated.connect(self._on_state_updated)
        self.worker.camera_status_changed.connect(self._on_camera_status_changed)

        self._connect_signals()
        self.worker.start()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _build_ui(self):
        self.canvas = WindowShell()
        self.setCentralWidget(self.canvas)

        root_layout = QVBoxLayout(self.canvas)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        root_layout.addWidget(self._build_toolbar())

        body = QWidget()
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(16, 14, 16, 16)
        body_layout.setSpacing(16)

        body_layout.addWidget(self._build_left_sidebar(), 0)
        body_layout.addLayout(self._build_right_stage(), 1)

        root_layout.addWidget(body, 1)

    def _build_toolbar(self):
        self.header_bar = QWidget()
        self.header_bar.setFixedHeight(52)
        self.canvas.set_toolbar_bottom(52)
        layout = QHBoxLayout(self.header_bar)
        layout.setContentsMargins(20, 0, 20, 0)
        layout.setSpacing(12)

        title = QLabel("Gesture Control")
        title.setObjectName("AppTitle")
        layout.addWidget(title)

        self.header_status_pill = AnimatedStatusPill(radius=11.5)
        pill_layout = QHBoxLayout(self.header_status_pill)
        pill_layout.setContentsMargins(10, 0, 11, 0)
        pill_layout.setSpacing(6)
        self.header_status_dot = StatusDot("#8E8E93", size=7)
        self.header_status_label = QLabel("Initializing")
        self.header_status_label.setObjectName("PillText")
        pill_layout.addWidget(self.header_status_dot)
        pill_layout.addWidget(self.header_status_label)
        layout.addWidget(self.header_status_pill)

        layout.addStretch(1)

        # Light / Dark segmented switch
        self.theme_segment = QFrame()
        self.theme_segment.setObjectName("SegmentedControl")
        self.theme_segment.setFixedHeight(CONTROL_HEIGHT)
        seg_layout = QHBoxLayout(self.theme_segment)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(2)

        self.light_btn = AnimatedButton("Light")
        self.light_btn.setCheckable(True)
        self.light_btn.setChecked(True)
        self.light_btn.setObjectName("SegmentButton")
        self.light_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self.dark_btn = AnimatedButton("Dark")
        self.dark_btn.setCheckable(True)
        self.dark_btn.setObjectName("SegmentButton")
        self.dark_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        seg_layout.addWidget(self.light_btn)
        seg_layout.addWidget(self.dark_btn)
        layout.addWidget(self.theme_segment)

        # Sound effects mute/unmute icon button
        self.sound_btn = AnimatedButton()
        self.sound_btn.setObjectName("IconButton")
        self.sound_btn.setCheckable(True)
        self.sound_btn.setFixedSize(CONTROL_HEIGHT + 2, CONTROL_HEIGHT)
        self.sound_btn.setIconSize(QSize(16, 16))
        self.sound_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.sound_btn.setToolTip("Mute sound effects")
        layout.addWidget(self.sound_btn)

        return self.header_bar

    def _build_left_sidebar(self):
        self.sidebar = SidebarPanel()
        sidebar_layout = QVBoxLayout(self.sidebar)
        sidebar_layout.setContentsMargins(12, 12, 12, 12)
        sidebar_layout.setSpacing(12)

        # 1. Floating primary control card: Master Hand Tracking
        self.tracking_card = MasterTrackingCard()
        self.tracking_toggle = self.tracking_card.toggle
        sidebar_layout.addWidget(self.tracking_card)

        # 2. Unified grouped panel: Feature Controls + Live Output
        self.grouped_panel = GroupedSettingsPanel()
        gp_layout = QVBoxLayout(self.grouped_panel)
        gp_layout.setContentsMargins(14, 13, 14, 14)
        gp_layout.setSpacing(10)

        # -- Section A: Feature Controls --
        fc_header = QHBoxLayout()
        fc_title = QLabel("Feature Controls")
        fc_title.setObjectName("SectionTitle")
        self.features_state_label = QLabel("Enabled")
        self.features_state_label.setObjectName("SecondaryText")
        fc_header.addWidget(fc_title)
        fc_header.addStretch(1)
        fc_header.addWidget(self.features_state_label)
        gp_layout.addLayout(fc_header)

        self.features_container = QWidget()
        rows_layout = QVBoxLayout(self.features_container)
        rows_layout.setContentsMargins(0, 0, 0, 0)
        rows_layout.setSpacing(7)

        self._features_dim_opacity = 1.0
        self._features_opacity_anim = _make_anim(
            self, 180, self._on_features_opacity_step
        )

        self.volume_toggle = ToggleSwitch(checked=True)
        self.track_nav_toggle = ToggleSwitch(checked=True)
        self.play_pause_toggle = ToggleSwitch(checked=True)

        self.feature_rows = []
        self.feature_text_labels = []
        for name, desc, toggle in (
            ("Volume Control", "Thumb-index pinch gesture", self.volume_toggle),
            ("Track Navigation", "Index swipe left or right", self.track_nav_toggle),
            ("Play / Pause", "Thumbs up or down in music mode", self.play_pause_toggle),
        ):
            row = FeatureRowFrame()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(10, 7, 10, 7)
            row_layout.setSpacing(8)
            text_col = QVBoxLayout()
            text_col.setSpacing(1)
            lbl = QLabel(name)
            lbl.setObjectName("RowTitle")
            sub = QLabel(desc)
            sub.setObjectName("MutedText")
            text_col.addWidget(lbl)
            text_col.addWidget(sub)
            row_layout.addLayout(text_col, 1)
            row_layout.addWidget(toggle)
            rows_layout.addWidget(row)
            self.feature_rows.append(row)
            self.feature_text_labels.append((lbl, sub))

        gp_layout.addWidget(self.features_container)

        # Hairline section divider inside grouped panel
        self.panel_divider = QFrame()
        self.panel_divider.setObjectName("PanelDivider")
        self.panel_divider.setFixedHeight(1)
        gp_layout.addWidget(self.panel_divider)

        # -- Section B: Live Output --
        oc_title = QLabel("Live Output")
        oc_title.setObjectName("SectionTitle")
        gp_layout.addWidget(oc_title)

        self.output_labels = {}
        for key, label_text in (
            ("mode", "Active Mode"),
            ("status", "Status"),
            ("hand_detected", "Hand Detected"),
        ):
            row = QHBoxLayout()
            row.setSpacing(8)
            k_lbl = QLabel(label_text)
            k_lbl.setObjectName("SecondaryText")
            v_lbl = QLabel("—")
            v_lbl.setObjectName("ValueText")
            v_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            row.addWidget(k_lbl)
            row.addStretch(1)
            row.addWidget(v_lbl)
            gp_layout.addLayout(row)
            self.output_labels[key] = v_lbl

        # Volume percentage + smooth horizontal progress bar
        vol_row = QHBoxLayout()
        vol_row.setSpacing(8)
        vol_k = QLabel("Volume")
        vol_k.setObjectName("SecondaryText")
        self.output_labels["volume"] = QLabel("—")
        self.output_labels["volume"].setObjectName("ValueText")
        self.output_labels["volume"].setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        vol_row.addWidget(vol_k)
        vol_row.addStretch(1)
        vol_row.addWidget(self.output_labels["volume"])
        gp_layout.addLayout(vol_row)

        self.volume_bar = QProgressBar()
        self.volume_bar.setObjectName("VolumeBar")
        self.volume_bar.setRange(0, 100)
        self.volume_bar.setValue(0)
        self.volume_bar.setTextVisible(False)
        self.volume_bar.setFixedHeight(5)
        self.volume_bar.setEnabled(False)
        gp_layout.addWidget(self.volume_bar)

        # Media Action status pill
        media_row = QHBoxLayout()
        media_row.setSpacing(8)
        media_k = QLabel("Media Action")
        media_k.setObjectName("SecondaryText")
        self.media_action_pill = AnimatedStatusPill(radius=10.5)
        media_pill_layout = QHBoxLayout(self.media_action_pill)
        media_pill_layout.setContentsMargins(9, 0, 10, 0)
        media_pill_layout.setSpacing(6)
        self.media_action_dot = StatusDot("#8E8E93", size=7)
        self.media_action_label = QLabel("Idle")
        self.media_action_label.setObjectName("PillText")
        media_pill_layout.addWidget(self.media_action_dot)
        media_pill_layout.addWidget(self.media_action_label)
        media_row.addWidget(media_k)
        media_row.addStretch(1)
        media_row.addWidget(self.media_action_pill)
        gp_layout.addLayout(media_row)
        gp_layout.addStretch(1)

        sidebar_layout.addWidget(self.grouped_panel, 1)
        return self.sidebar

    def _build_right_stage(self):
        stage_layout = QVBoxLayout()
        stage_layout.setContentsMargins(0, 0, 0, 0)
        stage_layout.setSpacing(10)

        # 1. Integrated Camera Viewfinder (with floating frosted status overlay)
        self.viewfinder = CameraViewfinder()
        self.camera_status_pill = self.viewfinder.status_overlay
        self.camera_status_dot = self.viewfinder.status_dot
        self.camera_status_label = self.viewfinder.status_label
        stage_layout.addWidget(self.viewfinder, 1)

        # 2. Compact, aligned Camera Control Bar directly beneath the viewfinder
        self.camera_bar = GroupedSettingsPanel()
        self.camera_bar.setFixedHeight(48)
        bar_layout = QHBoxLayout(self.camera_bar)
        bar_layout.setContentsMargins(12, 0, 12, 0)
        bar_layout.setSpacing(10)

        cam_lbl = QLabel("Device")
        cam_lbl.setObjectName("SecondaryText")
        bar_layout.addWidget(cam_lbl)

        self.camera_combo = QComboBox()
        self.camera_combo.setObjectName("CameraCombo")
        self.camera_combo.setFixedHeight(CONTROL_HEIGHT)
        self.camera_combo.setMinimumWidth(200)
        self._populate_cameras()
        bar_layout.addWidget(self.camera_combo, 1)

        self.retry_btn = AnimatedButton("Retry Camera")
        self.retry_btn.setObjectName("SecondaryButton")
        self.retry_btn.setFixedHeight(CONTROL_HEIGHT)
        self.retry_btn.setMinimumWidth(116)
        self.retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        bar_layout.addWidget(self.retry_btn)

        bar_divider = QFrame()
        bar_divider.setObjectName("BarDivider")
        bar_divider.setFixedSize(1, 20)
        bar_layout.addWidget(bar_divider)

        cam_toggle_lbl = QLabel("Camera")
        cam_toggle_lbl.setObjectName("SecondaryText")
        self.camera_toggle = ToggleSwitch(checked=True)
        bar_layout.addWidget(cam_toggle_lbl)
        bar_layout.addWidget(self.camera_toggle)

        stage_layout.addWidget(self.camera_bar, 0)
        return stage_layout

    def _populate_cameras(self):
        current_data = self.camera_combo.currentData()
        self.camera_combo.blockSignals(True)
        self.camera_combo.clear()

        cameras = list_available_cameras()
        if cameras:
            for idx, desc in cameras:
                self.camera_combo.addItem(desc, idx)
        else:
            self.camera_combo.addItem("Default Camera (0)", 0)

        if current_data is not None:
            match = self.camera_combo.findData(current_data)
            if match >= 0:
                self.camera_combo.setCurrentIndex(match)

        self.camera_combo.blockSignals(False)

    def _selected_camera_index(self):
        data = self.camera_combo.currentData()
        return int(data) if data is not None else 0

    # ------------------------------------------------------------------
    # Signal Wiring & Slots
    # ------------------------------------------------------------------

    def _connect_signals(self):
        self.light_btn.clicked.connect(lambda: self._apply_theme("light"))
        self.dark_btn.clicked.connect(lambda: self._apply_theme("dark"))
        self.sound_btn.toggled.connect(self._on_sound_toggled)

        self.tracking_card.toggled.connect(self._on_tracking_toggled)
        self.volume_toggle.toggled.connect(self.worker.set_volume_enabled)
        self.track_nav_toggle.toggled.connect(self.worker.set_track_nav_enabled)
        self.play_pause_toggle.toggled.connect(self.worker.set_play_pause_enabled)
        self.camera_toggle.toggled.connect(self._on_camera_toggled)
        self.camera_combo.currentIndexChanged.connect(self._on_camera_selected)
        self.retry_btn.clicked.connect(self._on_retry_camera)

    def _on_sound_toggled(self, muted):
        self._sound_muted = muted
        self.sound_fx.set_muted(muted)
        self.sound_btn.setToolTip(
            "Unmute sound effects" if muted else "Mute sound effects"
        )
        palette = THEMES[self._theme]
        self.sound_btn.setIcon(
            _create_speaker_icon(palette["text_primary"], muted=muted)
        )

    def _on_features_opacity_step(self, value):
        self._features_dim_opacity = float(value)
        self._apply_feature_label_dimming()

    def _apply_feature_label_dimming(self):
        primary = _lerp_color(
            QColor(THEMES["light"]["text_primary"]),
            QColor(THEMES["dark"]["text_primary"]),
            self._theme_t,
        )
        secondary = _lerp_color(
            QColor(THEMES["light"]["text_secondary"]),
            QColor(THEMES["dark"]["text_secondary"]),
            self._theme_t,
        )
        alpha = int(round(255 * self._features_dim_opacity))
        p_css = f"color: rgba({primary.red()}, {primary.green()}, {primary.blue()}, {alpha});"
        s_css = f"color: rgba({secondary.red()}, {secondary.green()}, {secondary.blue()}, {alpha});"
        for lbl, sub in self.feature_text_labels:
            lbl.setStyleSheet(p_css)
            sub.setStyleSheet(s_css)

    def _sync_feature_controls_enabled(self, tracking_enabled):
        """Enable or disable feature toggles based on Master Hand Tracking state."""
        self.features_container.setEnabled(tracking_enabled)
        for row in self.feature_rows:
            row.set_dimmed(not tracking_enabled)
        for toggle in (
            self.volume_toggle,
            self.track_nav_toggle,
            self.play_pause_toggle,
        ):
            toggle.setEnabled(tracking_enabled)

        _start_anim(
            self._features_opacity_anim,
            self._features_dim_opacity,
            1.0 if tracking_enabled else 0.42,
        )
        self.features_state_label.setText(
            "Enabled" if tracking_enabled else "Tracking Off"
        )

        if tracking_enabled:
            self.worker.set_volume_enabled(self.volume_toggle.isChecked())
            self.worker.set_track_nav_enabled(self.track_nav_toggle.isChecked())
            self.worker.set_play_pause_enabled(self.play_pause_toggle.isChecked())

    def _on_tracking_toggled(self, enabled):
        self._sync_feature_controls_enabled(enabled)
        self.worker.set_tracking_enabled(enabled)
        if not self._sound_muted:
            if enabled:
                self.sound_fx.play_on()
            else:
                self.sound_fx.play_off()

    def _on_camera_toggled(self, enabled):
        if not enabled:
            self.viewfinder.clear_frame(
                "Camera Off",
                "Turn on the camera toggle to resume the feed",
            )
        else:
            self.viewfinder.clear_frame(
                "Starting camera...",
                "Connecting to selected video device",
            )
        self.worker.set_camera_enabled(enabled)

    def _on_camera_selected(self, _combo_idx):
        cam_idx = self._selected_camera_index()
        if self.camera_toggle.isChecked():
            self.viewfinder.clear_frame(
                "Switching camera...",
                f"Connecting to camera {cam_idx}",
            )
        self.worker.set_camera_index(cam_idx)

    def _on_retry_camera(self):
        self._populate_cameras()
        if not self.camera_toggle.isChecked():
            self.camera_toggle.setChecked(True)
        else:
            self.viewfinder.clear_frame(
                "Retrying camera...",
                "Attempting to open selected video device",
            )
            self.worker.retry_camera()

    def _on_frame_ready(self, image):
        if self.camera_toggle.isChecked():
            self.viewfinder.set_frame(image)

    def _on_camera_status_changed(self, status):
        self._camera_status = status
        palette = THEMES[self._theme]
        self.camera_status_label.setText(status)
        self.camera_status_pill.trigger_pulse(status)
        self.viewfinder._position_overlay()

        if status == "Camera On":
            self.camera_status_dot.set_color(palette["status_green"])
        elif status == "Camera Off":
            self.camera_status_dot.set_color(palette["status_gray"])
            self.viewfinder.clear_frame(
                "Camera Off",
                "Turn on the camera toggle to resume the feed",
            )
        else:
            self.camera_status_dot.set_color(palette["status_red"])
            self.viewfinder.clear_frame(
                "Camera Unavailable",
                "Check webcam permissions/connection or click Retry Camera",
            )

    @staticmethod
    def _resolve_media_action(state):
        """Map GestureEngine state/last_action to one of the 5 Media Action pill states."""
        last_action = state.get("last_action")
        status = state.get("status")

        action_map = {
            "Play": "Playing",
            "Pause": "Paused",
            "Next": "Next Track",
            "Previous": "Previous Track",
        }
        if last_action in action_map:
            return action_map[last_action]

        status_map = {
            "PLAYING MUSIC": "Playing",
            "PAUSING MUSIC": "Paused",
            "NEXT TRACK": "Next Track",
            "PREVIOUS TRACK": "Previous Track",
        }
        if status in status_map:
            return status_map[status]

        return "Idle"

    def _update_media_action_pill(self, media_text):
        palette = THEMES[self._theme]
        self._media_action_text = media_text
        self.media_action_label.setText(media_text)
        self.media_action_pill.trigger_pulse(media_text)

        if media_text == "Playing":
            self.media_action_dot.set_color(palette["status_green"])
        elif media_text == "Paused":
            self.media_action_dot.set_color(palette["status_amber"])
        elif media_text in ("Next Track", "Previous Track"):
            self.media_action_dot.set_color(palette["accent"])
        else:
            self.media_action_dot.set_color(palette["status_gray"])

    def _on_volume_step(self, value):
        self.volume_bar.setValue(int(round(value)))

    def _on_state_updated(self, state):
        palette = THEMES[self._theme]
        mode = state.get("mode")
        status = state.get("status") or "—"
        volume = state.get("volume")
        hand_detected = bool(state.get("hand_detected", False))

        self.output_labels["mode"].setText(mode.capitalize() if mode else "Idle")
        self.output_labels["status"].setText(status)
        self.output_labels["hand_detected"].setText("Yes" if hand_detected else "No")

        if volume is not None:
            clamped_vol = max(0, min(100, int(volume)))
            self.output_labels["volume"].setText(f"{clamped_vol}%")
            self.volume_bar.setEnabled(True)
            if clamped_vol != self._target_volume:
                self._target_volume = clamped_vol
                _start_anim(self._volume_anim, self.volume_bar.value(), clamped_vol)
        else:
            self._target_volume = None
            self.output_labels["volume"].setText("—")
            self._volume_anim.stop()
            self.volume_bar.setValue(0)
            self.volume_bar.setEnabled(False)

        self._update_media_action_pill(self._resolve_media_action(state))

        # Update top toolbar live status indicator
        if self._camera_status == "Camera Off":
            header_text = "Camera Off"
            header_dot = palette["status_gray"]
        elif self._camera_status == "Camera Unavailable":
            header_text = "Camera Unavailable"
            header_dot = palette["status_red"]
        elif not self.tracking_toggle.isChecked():
            header_text = "Tracking Paused"
            header_dot = palette["status_amber"]
        elif mode == "volume":
            header_text = "Volume Mode"
            header_dot = palette["status_green"]
        elif mode == "music":
            header_text = "Music Mode"
            header_dot = palette["accent"]
        elif hand_detected:
            header_text = "Hand Detected"
            header_dot = palette["status_green"]
        else:
            header_text = "Ready"
            header_dot = palette["status_gray"]

        self.header_status_label.setText(header_text)
        self.header_status_dot.set_color(header_dot)
        self.header_status_pill.trigger_pulse(header_text)

    # ------------------------------------------------------------------
    # Theme System
    # ------------------------------------------------------------------

    def _on_theme_step(self, t):
        self._theme_t = float(t)
        self._sync_custom_surfaces()

    def _sync_custom_surfaces(self):
        t = self._theme_t
        self.canvas.set_theme_progress(t)
        self.sidebar.set_theme_progress(t)
        self.tracking_card.set_theme_progress(t, self._theme)
        self.grouped_panel.set_theme_progress(t)
        self.camera_bar.set_theme_progress(t)

        for row in self.feature_rows:
            row.set_theme_progress(t)
        self._apply_feature_label_dimming()

        self.header_status_pill.set_theme_progress(t)
        self.media_action_pill.set_theme_progress(t)

        self.light_btn.set_theme_progress(t)
        self.dark_btn.set_theme_progress(t)
        self.sound_btn.set_theme_progress(t)
        self.retry_btn.set_theme_progress(t)

        accent = _lerp_color(
            QColor(THEMES["light"]["accent"]),
            QColor(THEMES["dark"]["accent"]),
            t,
        )
        off_col = _lerp_color(
            QColor(THEMES["light"]["toggle_off"]),
            QColor(THEMES["dark"]["toggle_off"]),
            t,
        )
        for toggle in (
            self.volume_toggle,
            self.track_nav_toggle,
            self.play_pause_toggle,
            self.camera_toggle,
        ):
            toggle.set_theme_colors(accent.name(), off_col.name())

        self.viewfinder.set_theme_progress(t)

    def _apply_theme(self, theme_name, animate=True):
        self._theme = theme_name
        palette = THEMES[theme_name]
        target_t = 1.0 if theme_name == "dark" else 0.0

        self.light_btn.setChecked(theme_name == "light")
        self.dark_btn.setChecked(theme_name == "dark")

        if animate:
            _start_anim(self._theme_anim, self._theme_t, target_t)
        else:
            self._theme_anim.stop()
            self._theme_t = target_t
            self._sync_custom_surfaces()

        self.sound_btn.setIcon(
            _create_speaker_icon(palette["text_primary"], muted=self._sound_muted)
        )
        self._update_media_action_pill(self._media_action_text)

        if hasattr(self, "worker"):
            self._on_camera_status_changed(self._camera_status)

        qss = f"""
        QWidget {{
            font-family: "{self._font_family}", "SF Pro Text", "Inter", "Segoe UI", sans-serif;
            font-size: 13px;
            color: {palette["text_primary"]};
        }}
        QLabel#AppTitle {{
            font-size: 15px;
            font-weight: 600;
            color: {palette["text_primary"]};
        }}
        QLabel#SectionTitle {{
            font-size: 12.5px;
            font-weight: 600;
            color: {palette["text_primary"]};
        }}
        QLabel#RowTitle {{
            font-size: 12.5px;
            font-weight: 500;
            color: {palette["text_primary"]};
        }}
        QLabel#SecondaryText {{
            font-size: 12px;
            font-weight: 400;
            color: {palette["text_secondary"]};
        }}
        QLabel#MutedText {{
            font-size: 11px;
            font-weight: 400;
            color: {palette["text_secondary"]};
        }}
        QLabel#ValueText {{
            font-size: 12px;
            font-weight: 500;
            color: {palette["text_primary"]};
        }}
        QLabel#PillText {{
            font-size: 11.5px;
            font-weight: 500;
            color: {palette["text_primary"]};
        }}
        QFrame#PanelDivider, QFrame#BarDivider {{
            background-color: {palette["divider"]};
            border: none;
        }}
        QProgressBar#VolumeBar {{
            background-color: {palette["surface_subtle"]};
            border: 1px solid {palette["border"]};
            border-radius: 2px;
        }}
        QProgressBar#VolumeBar::chunk {{
            background-color: {palette["accent"]};
            border-radius: 2px;
        }}
        QProgressBar#VolumeBar:disabled::chunk {{
            background-color: {palette["toggle_off"]};
        }}
        QFrame#SegmentedControl {{
            background-color: {palette["surface_subtle"]};
            border: 1px solid {palette["border"]};
            border-radius: 8px;
        }}
        QComboBox#CameraCombo {{
            background-color: {palette["surface_subtle"]};
            border: 1px solid {palette["border"]};
            border-radius: 8px;
            padding: 0 10px;
            font-size: 12px;
            color: {palette["text_primary"]};
        }}
        QComboBox#CameraCombo:hover {{
            border-color: {palette["accent"]};
        }}
        QComboBox#CameraCombo::drop-down {{
            border: none;
            width: 22px;
        }}
        QComboBox QAbstractItemView {{
            background-color: {palette["surface"]};
            color: {palette["text_primary"]};
            border: 1px solid {palette["border_hex"]};
            selection-background-color: {palette["accent"]};
            selection-color: #FFFFFF;
            outline: 0;
        }}
        """
        self.setStyleSheet(qss)

    def closeEvent(self, event):
        """Ensure background worker stops and releases camera resources cleanly."""
        self.worker.stop()
        super().closeEvent(event)


GestureControlWindow = MainWindow


def run_app():
    """Launch the Gesture Control PySide6 desktop application."""
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    run_app()
