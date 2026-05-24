import sys
import torch
import torch.nn as nn
import numpy as np
from PIL import Image

from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout
)
from PyQt5.QtGui import QPainter, QPen, QImage, QPixmap
from PyQt5.QtCore import Qt, QPoint

from spikingjelly.activation_based import neuron, layer, surrogate, encoding, functional


class SpikingBrain(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            layer.Flatten(),
            layer.Linear(28 * 28, 400),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan()),

            layer.Linear(400, 400),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan()),

            layer.Linear(400, 10),
            neuron.LIFNode(tau=2.0, surrogate_function=surrogate.ATan())
        )

    def forward(self, x):
        return self.net(x)


class DrawingCanvas(QWidget):
    def __init__(self):
        super().__init__()

        self.setFixedSize(280, 280)

        self.image = QImage(280, 280, QImage.Format_RGB32)
        self.image.fill(Qt.black)

        self.last_point = QPoint()
        self.drawing = False

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.drawImage(self.rect(), self.image, self.image.rect())

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.last_point = event.pos()
            self.drawing = True

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton and self.drawing:
            painter = QPainter(self.image)
            pen = QPen(Qt.white, 22, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            painter.setPen(pen)
            painter.drawLine(self.last_point, event.pos())
            self.last_point = event.pos()
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.drawing = False

    def clear(self):
        self.image.fill(Qt.black)
        self.update()


def canvas_to_tensor(qimage):
    import numpy as np
    import torch
    from PIL import Image

    # Convert QImage to grayscale
    qimage = qimage.convertToFormat(QImage.Format_Grayscale8)

    width = qimage.width()
    height = qimage.height()
    bytes_per_line = qimage.bytesPerLine()

    ptr = qimage.bits()
    ptr.setsize(height * bytes_per_line)

    arr = np.frombuffer(ptr, np.uint8).reshape((height, bytes_per_line))
    img = arr[:, :width].copy()

    # Find white pixels, meaning the drawn digit
    coords = np.column_stack(np.where(img > 20))

    # If canvas is empty
    if coords.size == 0:
        img_tensor = torch.zeros((1, 1, 28, 28), dtype=torch.float32)
        return img_tensor

    # Bounding box around digit
    y_min, x_min = coords.min(axis=0)
    y_max, x_max = coords.max(axis=0)

    digit = img[y_min:y_max + 1, x_min:x_max + 1]

    # Resize while keeping aspect ratio
    h, w = digit.shape
    scale = 20.0 / max(h, w)

    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    pil_digit = Image.fromarray(digit)
    pil_digit = pil_digit.resize((new_w, new_h), Image.Resampling.LANCZOS)

    digit_resized = np.array(pil_digit)

    # Put digit in center of 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.uint8)

    x_offset = (28 - new_w) // 2
    y_offset = (28 - new_h) // 2

    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = digit_resized

    # Center using center of mass, closer to MNIST style
    ys, xs = np.where(canvas > 20)

    if len(xs) > 0:
        weights = canvas[ys, xs].astype(np.float32)
        center_x = np.average(xs, weights=weights)
        center_y = np.average(ys, weights=weights)

        shift_x = int(round(14 - center_x))
        shift_y = int(round(14 - center_y))

        shifted = np.zeros_like(canvas)

        src_x1 = max(0, -shift_x)
        src_x2 = min(28, 28 - shift_x)
        dst_x1 = max(0, shift_x)
        dst_x2 = min(28, 28 + shift_x)

        src_y1 = max(0, -shift_y)
        src_y2 = min(28, 28 - shift_y)
        dst_y1 = max(0, shift_y)
        dst_y2 = min(28, 28 + shift_y)

        shifted[dst_y1:dst_y2, dst_x1:dst_x2] = canvas[src_y1:src_y2, src_x1:src_x2]
        canvas = shifted

    # Normalize
    img_arr = canvas.astype(np.float32) / 255.0

    tensor = torch.tensor(img_arr, dtype=torch.float32)
    tensor = tensor.view(1, 1, 28, 28)

    return tensor

def predict_digit(model, qimage, device):
    model.eval()

    encoder = encoding.PoissonEncoder()
    T = 128

    image_tensor = canvas_to_tensor(qimage).to(device)

    functional.reset_net(model)

    out_fr = 0

    with torch.no_grad():
        for _ in range(T):
            spike_image = encoder(image_tensor)
            out_fr += model(spike_image)

        out_fr = out_fr / T

        prediction = out_fr.argmax(1).item()

        # Firing-rate confidence, better for SNN than softmax confidence
        confidence = out_fr[0, prediction].item() * 100

    functional.reset_net(model)

    return prediction, confidence

class SNNApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("SNN MNIST Digit Recognizer")
        self.setGeometry(300, 150, 450, 520)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.model = SpikingBrain().to(self.device)
        self.model.load_state_dict(
            torch.load("spiking_brain_mnist.pth", map_location=self.device)
        )
        self.model.eval()

        self.title = QLabel("Draw a Digit 0–9")
        self.title.setAlignment(Qt.AlignCenter)
        self.title.setStyleSheet("font-size: 24px; font-weight: bold;")

        self.canvas = DrawingCanvas()

        self.result_label = QLabel("Prediction: None")
        self.result_label.setAlignment(Qt.AlignCenter)
        self.result_label.setStyleSheet("font-size: 24px; font-weight: bold;")

        self.confidence_label = QLabel("Confidence: None")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        self.confidence_label.setStyleSheet("font-size: 16px;")

        self.predict_button = QPushButton("Predict")
        self.predict_button.setStyleSheet(
            "font-size: 16px; padding: 10px; background-color: #111111; color: white;"
        )
        self.predict_button.clicked.connect(self.predict)

        self.clear_button = QPushButton("Clear")
        self.clear_button.setStyleSheet(
            "font-size: 16px; padding: 10px;"
        )
        self.clear_button.clicked.connect(self.clear_canvas)

        button_layout = QHBoxLayout()
        button_layout.addWidget(self.predict_button)
        button_layout.addWidget(self.clear_button)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.title)
        main_layout.addWidget(self.canvas, alignment=Qt.AlignCenter)
        main_layout.addWidget(self.result_label)
        main_layout.addWidget(self.confidence_label)
        main_layout.addLayout(button_layout)

        self.setLayout(main_layout)

    def predict(self):
        digit, confidence = predict_digit(
            self.model,
            self.canvas.image,
            self.device
        )

        self.result_label.setText(f"Prediction: {digit}")
        self.confidence_label.setText(f"Confidence: {confidence:.2f}%")

    def clear_canvas(self):
        self.canvas.clear()
        self.result_label.setText("Prediction: None")
        self.confidence_label.setText("Confidence: None")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SNNApp()
    window.show()
    sys.exit(app.exec_())