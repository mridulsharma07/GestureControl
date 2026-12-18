"""CLI runner for GestureControl using GestureEngine."""

import sys
import time

import cv2

from gesture_engine import GestureEngine


def main():
    """Run the GestureControl webcam loop in a window until 'q' is pressed."""
    engine = GestureEngine()

    if not engine.is_camera_opened():
        print("Could not access webcam.")
        engine.release()
        sys.exit(1)

    try:
        while True:
            frame, _state = engine.process_frame()

            if frame is None:
                if not engine.camera_enabled:
                    time.sleep(0.05)
                    continue
                break

            cv2.imshow("GestureControl", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    except KeyboardInterrupt:
        pass
    finally:
        engine.release()
        cv2.destroyAllWindows()
        print("GestureControl closed.")


if __name__ == "__main__":
    main()
