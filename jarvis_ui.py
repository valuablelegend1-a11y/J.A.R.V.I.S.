import sys
from pathlib import Path

import cv2
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QFont, QImage, QPixmap
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QWidget

from jarvis_core.ui_state import enqueue_ui_input, get_ui_output, get_ui_state


PROJECT_ROOT = Path(__file__).resolve().parent
HOME = Path.home()

PROCESSING_NAMES = ["JarvisProcessing0001-0250.mp4"]
SPEAKING_NAMES = ["jarvisSpeaking0001-0250.mp4", "JarvisSpeaking0001-0250.mp4"]
SEARCH_DIRS = [
    PROJECT_ROOT,
    PROJECT_ROOT / "media",
    PROJECT_ROOT / "assets",
    PROJECT_ROOT / "data" / "media",
    HOME / "Downloads",
    HOME / "Videos",
]


def find_media_file(names):
    for directory in SEARCH_DIRS:
        for name in names:
            candidate = directory / name
            if candidate.exists():
                return candidate
    return None


class JarvisDisplay(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("J.A.R.V.I.S. Core")
        self.setMinimumSize(900, 650)
        self.resize(1100, 720)

        self.processing_video = find_media_file(PROCESSING_NAMES)
        self.speaking_video = find_media_file(SPEAKING_NAMES)
        self.state = "PROCESSING"
        self.cap = None
        self.current_video = None
        self.current_frame = 0
        self.frame_count = 250

        self.central_widget = QWidget(self)
        self.central_widget.setStyleSheet("background-color: black;")
        self.setCentralWidget(self.central_widget)

        self.video_label = QLabel(self.central_widget)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: black; color: #7fdcff; font-size: 22px;")
        self.video_label.setMinimumSize(1, 1)

        self.input_bar = QWidget(self.central_widget)
        self.input_bar.setStyleSheet("background-color: rgba(0, 0, 0, 170);")
        self.input_layout = QHBoxLayout(self.input_bar)
        self.input_layout.setContentsMargins(10, 6, 10, 10)
        self.input_layout.setSpacing(6)

        self.prompt_label = QLabel(">>>", self.input_bar)
        self.prompt_label.setFont(QFont("Consolas", 11, QFont.Weight.Bold))
        self.prompt_label.setStyleSheet("color: #FF6600;")
        self.input_layout.addWidget(self.prompt_label)

        self.terminal_input = QLineEdit(self.input_bar)
        self.terminal_input.setFont(QFont("Consolas", 11))
        self.terminal_input.setPlaceholderText("Type to Jarvis and press Enter")
        self.terminal_input.setStyleSheet(
            """
            QLineEdit {
                background-color: #050505;
                color: #FF6600;
                border: 1px solid #FF6600;
                border-radius: 4px;
                padding: 5px;
            }
            """
        )
        self.terminal_input.returnPressed.connect(self.send_input_to_jarvis)
        self.input_layout.addWidget(self.terminal_input, stretch=1)

        self.output_line = QLabel("", self.central_widget)
        self.output_line.setFont(QFont("Consolas", 11))
        self.output_line.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.output_line.setStyleSheet(
            """
            QLabel {
                background-color: rgba(0, 0, 0, 170);
                color: #7fdcff;
                padding: 4px 12px;
            }
            """
        )

        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.play_frame)
        self.frame_timer.start(42)

        self.state_timer = QTimer(self)
        self.state_timer.timeout.connect(self.check_system_state)
        self.state_timer.start(40)

        self.output_timer = QTimer(self)
        self.output_timer.timeout.connect(self.check_output_line)
        self.output_timer.start(80)

        self.open_video(self.processing_video, self.current_frame)
        self.output_line.raise_()
        self.input_bar.raise_()
        self.terminal_input.setFocus()

    def send_input_to_jarvis(self):
        text = self.terminal_input.text().strip()
        if not text:
            return
        enqueue_ui_input(text)
        self.terminal_input.clear()

    def check_system_state(self):
        desired = "SPEAKING" if get_ui_state() == "SPEAKING" else "PROCESSING"
        if desired != self.state:
            self.transition_to_state(desired)

    def check_output_line(self):
        text = get_ui_output()
        if text != self.output_line.text():
            self.output_line.setText(text)

    def transition_to_state(self, new_state):
        frame = self.capture_current_frame_index()
        self.release_capture()
        self.state = new_state
        if new_state == "SPEAKING":
            self.open_video(self.speaking_video, frame)
        else:
            self.open_video(self.processing_video, frame)

    def open_video(self, path, start_frame=0):
        self.current_video = path
        if not path:
            self.video_label.setText("J.A.R.V.I.S. visual media not found")
            return

        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            self.video_label.setText(f"Could not open {path.name}")
            return

        count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 250
        self.frame_count = max(count, 1)
        fps = self.cap.get(cv2.CAP_PROP_FPS) or 24
        self.frame_timer.setInterval(max(1, round(1000 / fps)))
        self.current_frame = start_frame % self.frame_count
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.current_frame)

    def play_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return

        ret, frame = self.cap.read()
        if not ret:
            self.current_frame = 0
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                return

        self.current_frame = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)) % self.frame_count
        self.video_label.setPixmap(self.scaled_pixmap(self.frame_to_pixmap(frame)))

    def capture_current_frame_index(self):
        if self.cap is not None and self.cap.isOpened():
            position = int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
            if self.frame_count:
                self.current_frame = position % self.frame_count
        return self.current_frame

    def frame_to_pixmap(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(rgb.data, width, height, channels * width, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(image.copy())

    def scaled_pixmap(self, pixmap):
        return pixmap.scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        width = self.central_widget.width()
        height = self.central_widget.height()
        input_height = 48
        output_height = 30
        self.video_label.setGeometry(0, 0, width, height)
        self.input_bar.setGeometry(0, max(0, height - input_height), width, input_height)
        self.output_line.setGeometry(0, max(0, height - input_height - output_height), width, output_height)
        self.output_line.raise_()
        self.input_bar.raise_()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_F11:
            self.showNormal() if self.isFullScreen() else self.showFullScreen()
            return
        if event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
            return
        super().keyPressEvent(event)

    def release_capture(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def closeEvent(self, event):
        self.release_capture()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    window = JarvisDisplay()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
