"""Synthesized in-memory glass-like sound effects using NumPy and QtMultimedia."""

import numpy as np
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QObject
from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QMediaDevices


def _synthesize_glass_note(
    freq_hz,
    duration_s,
    sample_rate=44100,
    amplitude=0.18,
    attack_s=0.008,
    release_s=0.025,
):
    """Generate a single clean glass-like harmonic note as float32 samples."""
    num_samples = max(1, int(sample_rate * duration_s))
    t = np.arange(num_samples, dtype=np.float64) / sample_rate

    # Fundamental + soft glass-bell overtones with faster upper-partial decay
    fundamental = np.sin(2.0 * np.pi * freq_hz * t) * np.exp(-t / (duration_s * 0.55))
    second_partial = (
        0.24
        * np.sin(2.0 * np.pi * (freq_hz * 2.0) * t)
        * np.exp(-t / (duration_s * 0.30))
    )
    third_partial = (
        0.08
        * np.sin(2.0 * np.pi * (freq_hz * 3.01) * t)
        * np.exp(-t / (duration_s * 0.18))
    )

    wave = fundamental + second_partial + third_partial

    # Smooth cosine fade-in / fade-out envelope to prevent clicks
    envelope = np.ones(num_samples, dtype=np.float64)
    attack_samples = min(num_samples // 3, int(sample_rate * attack_s))
    release_samples = min(num_samples // 2, int(sample_rate * release_s))

    if attack_samples > 0:
        envelope[:attack_samples] = 0.5 * (
            1.0 - np.cos(np.pi * np.arange(attack_samples) / attack_samples)
        )
    if release_samples > 0:
        envelope[-release_samples:] = 0.5 * (
            1.0 + np.cos(np.pi * np.arange(release_samples) / release_samples)
        )

    wave = wave * envelope
    peak = np.max(np.abs(wave))
    if peak > 0:
        wave = wave / peak

    return (wave * amplitude).astype(np.float32)


def _pcm16_bytes(samples):
    """Convert normalized float32 samples in [-1, 1] to little-endian PCM16 bytes."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    return pcm.tobytes()


def generate_on_chime(sample_rate=44100):
    """Generate a subtle upward two-note glass-like chime (A5 -> E6)."""
    note1 = _synthesize_glass_note(
        freq_hz=880.0,
        duration_s=0.14,
        sample_rate=sample_rate,
        amplitude=0.17,
    )
    note2 = _synthesize_glass_note(
        freq_hz=1318.51,
        duration_s=0.22,
        sample_rate=sample_rate,
        amplitude=0.20,
    )

    gap_samples = int(sample_rate * 0.065)
    total_len = max(len(note1), gap_samples + len(note2))
    mixed = np.zeros(total_len, dtype=np.float32)
    mixed[: len(note1)] += note1
    mixed[gap_samples : gap_samples + len(note2)] += note2
    return _pcm16_bytes(mixed)


def generate_off_tone(sample_rate=44100):
    """Generate a gentle downward glass-like tone (A5 -> D5)."""
    note1 = _synthesize_glass_note(
        freq_hz=880.0,
        duration_s=0.11,
        sample_rate=sample_rate,
        amplitude=0.15,
    )
    note2 = _synthesize_glass_note(
        freq_hz=587.33,
        duration_s=0.18,
        sample_rate=sample_rate,
        amplitude=0.16,
    )

    gap_samples = int(sample_rate * 0.055)
    total_len = max(len(note1), gap_samples + len(note2))
    mixed = np.zeros(total_len, dtype=np.float32)
    mixed[: len(note1)] += note1
    mixed[gap_samples : gap_samples + len(note2)] += note2
    return _pcm16_bytes(mixed)


class SoundFX(QObject):
    """Non-blocking synthesized sound feedback controller using QtMultimedia."""

    SAMPLE_RATE = 44100

    def __init__(self, parent=None, muted=False):
        super().__init__(parent)
        self._muted = bool(muted)
        self._on_bytes = generate_on_chime(self.SAMPLE_RATE)
        self._off_bytes = generate_off_tone(self.SAMPLE_RATE)

        self._audio_sink = None
        self._audio_buffer = None
        self._audio_data = None

        self._format = QAudioFormat()
        self._format.setSampleRate(self.SAMPLE_RATE)
        self._format.setChannelCount(1)
        self._format.setSampleFormat(QAudioFormat.SampleFormat.Int16)

    @property
    def muted(self):
        return self._muted

    def is_muted(self):
        """Return True if sound effects are muted."""
        return self._muted

    def set_muted(self, muted):
        """Mute or unmute sound playback."""
        self._muted = bool(muted)
        if self._muted:
            self._cleanup_active_playback()

    def _cleanup_active_playback(self):
        """Stop and release any currently active QAudioSink and QBuffer."""
        sink = self._audio_sink
        buf = self._audio_buffer
        self._audio_sink = None
        self._audio_buffer = None
        self._audio_data = None

        if sink is not None:
            try:
                sink.stateChanged.disconnect(self._on_sink_state_changed)
            except Exception:
                pass
            try:
                sink.stop()
            except Exception:
                pass
            sink.deleteLater()

        if buf is not None:
            try:
                buf.close()
            except Exception:
                pass
            buf.deleteLater()

    def _on_sink_state_changed(self, state):
        """Clean up audio resources once non-blocking playback finishes."""
        if state in (QAudio.State.IdleState, QAudio.State.StoppedState):
            self._cleanup_active_playback()

    def _play_pcm(self, pcm_bytes):
        """Play raw PCM16 mono bytes asynchronously without blocking the UI."""
        if self._muted or not pcm_bytes:
            return False

        try:
            device = QMediaDevices.defaultAudioOutput()
            if device.isNull():
                return False

            if not device.isFormatSupported(self._format):
                return False

            self._cleanup_active_playback()

            self._audio_data = QByteArray(pcm_bytes)
            self._audio_buffer = QBuffer(self)
            self._audio_buffer.setData(self._audio_data)
            if not self._audio_buffer.open(QIODevice.OpenModeFlag.ReadOnly):
                self._cleanup_active_playback()
                return False

            self._audio_sink = QAudioSink(device, self._format, self)
            self._audio_sink.setVolume(0.75)
            self._audio_sink.stateChanged.connect(self._on_sink_state_changed)
            self._audio_sink.start(self._audio_buffer)
            return True
        except Exception:
            self._cleanup_active_playback()
            return False

    def play_on(self):
        """Play the subtle upward two-note glass chime."""
        return self._play_pcm(self._on_bytes)

    def play_off(self):
        """Play the gentle downward glass tone."""
        return self._play_pcm(self._off_bytes)


_default_fx = None


def _get_default_fx():
    global _default_fx
    if _default_fx is None:
        _default_fx = SoundFX()
    return _default_fx


def play_on():
    """Play the ON chime using the shared SoundFX instance."""
    return _get_default_fx().play_on()


def play_off():
    """Play the OFF tone using the shared SoundFX instance."""
    return _get_default_fx().play_off()


def set_muted(muted):
    """Set mute state on the shared SoundFX instance."""
    _get_default_fx().set_muted(muted)
