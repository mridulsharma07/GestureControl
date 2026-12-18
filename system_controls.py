"""Cross-platform system volume and media playback controls."""

import platform
import subprocess


_VALID_MEDIA_ACTIONS = ("play", "pause", "next", "previous")


def _clamp_percent(percent):
    """Clamp a numeric percentage into the integer range [0, 100]."""
    return max(0, min(100, int(round(percent))))


def _set_volume_linux(percent):
    """Set master volume on Linux using pactl."""
    subprocess.run(
        [
            "pactl",
            "set-sink-volume",
            "@DEFAULT_SINK@",
            f"{percent}%",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=2,
        check=True,
    )
    return True


def _set_volume_windows(percent):
    """Set master volume on Windows using pycaw."""
    from ctypes import POINTER, cast
    import comtypes
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    com_initialized = False
    try:
        comtypes.CoInitialize()
        com_initialized = True
    except Exception:
        pass

    try:
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(
            IAudioEndpointVolume._iid_,
            CLSCTX_ALL,
            None,
        )
        volume = cast(interface, POINTER(IAudioEndpointVolume))
        volume.SetMasterVolumeLevelScalar(percent / 100.0, None)
        return True
    finally:
        if com_initialized:
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass


def _set_volume_darwin(percent):
    """Set master output volume on macOS using osascript."""
    subprocess.run(
        [
            "osascript",
            "-e",
            f"set volume output volume {percent}",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=2,
        check=True,
    )
    return True


def set_volume(percent):
    """Set the system output volume to a percentage (0-100).

    Detects the operating system via ``platform.system()`` and dispatches to
    the platform-specific handler. Missing tools or runtime failures fail
    silently and return ``False``.
    """
    try:
        clamped = _clamp_percent(percent)
        system = platform.system()

        if system == "Linux":
            return _set_volume_linux(clamped)
        if system == "Windows":
            return _set_volume_windows(clamped)
        if system == "Darwin":
            return _set_volume_darwin(clamped)
        return False
    except Exception:
        return False


def _control_music_linux(action):
    """Control media playback on Linux using playerctl."""
    commands = {
        "play": ["playerctl", "play"],
        "pause": ["playerctl", "pause"],
        "next": ["playerctl", "next"],
        "previous": ["playerctl", "previous"],
    }
    result = subprocess.run(
        commands[action],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=2,
    )
    return result.returncode == 0


def _control_music_windows(action):
    """Control media playback on Windows using pyautogui media keys."""
    import pyautogui

    key_map = {
        "play": "playpause",
        "pause": "playpause",
        "next": "nexttrack",
        "previous": "prevtrack",
    }
    pyautogui.press(key_map[action])
    return True


def _control_music_darwin(action):
    """Control media playback on macOS using osascript."""
    command_map = {
        "play": "play",
        "pause": "pause",
        "next": "next track",
        "previous": "previous track",
    }
    applescript_cmd = command_map[action]
    script = (
        'if application "Spotify" is running then\n'
        f'    tell application "Spotify" to {applescript_cmd}\n'
        'else if application "Music" is running then\n'
        f'    tell application "Music" to {applescript_cmd}\n'
        'else\n'
        '    error "No active media player found"\n'
        'end if'
    )
    result = subprocess.run(
        ["osascript", "-e", script],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=2,
    )
    return result.returncode == 0


def control_music(action):
    """Trigger a media playback action (``play``, ``pause``, ``next``, ``previous``).

    Detects the operating system via ``platform.system()`` and dispatches to
    the platform-specific handler. Missing tools or runtime failures fail
    silently and return ``False``.
    """
    try:
        if action not in _VALID_MEDIA_ACTIONS:
            return False

        system = platform.system()

        if system == "Linux":
            return _control_music_linux(action)
        if system == "Windows":
            return _control_music_windows(action)
        if system == "Darwin":
            return _control_music_darwin(action)
        return False
    except Exception:
        return False
