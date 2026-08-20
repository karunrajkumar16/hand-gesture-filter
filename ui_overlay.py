import cv2


def draw_hud(frame, style_idx, style_name, status_text, fps):
    """Draws top HUD banner with current style serial number, name, status, and FPS meter."""
    h, w = frame.shape[:2]
    banner_h = 64
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)

    serial_label = f"{style_idx + 1:02d} \u2014 {style_name}"
    cv2.putText(frame, f"Style: {serial_label}", (16, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, status_text, (16, 52),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:.1f} FPS", (w - 110, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (180, 255, 180), 2, cv2.LINE_AA)
    return frame


def draw_instructions(frame):
    """Draws bottom banner instructions."""
    h, w = frame.shape[:2]
    lines = [
        "Form an L-frame with both hands to open the live filter panel",
        "Right hand pinch / [ ] keys = cycle filter style  |  R = reset  |  Q = quit",
    ]
    y = h - 46
    for line in lines:
        cv2.putText(frame, line, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        y += 22
    return frame