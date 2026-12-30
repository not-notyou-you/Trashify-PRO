"""Pemuatan model dan prediksi. Dipakai oleh app.py dan test.py.

Jika terjadi kegagalan, fungsi di sini melempar exception dan tidak pernah
mengembalikan hasil tiruan: tebakan palsu berbahaya untuk limbah B3.
"""
import os
import pickle
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'waste_classifier.onnx')
CLASS_NAMES_PATH = os.path.join(BASE_DIR, 'class_names.pkl')
DEFAULT_CLASS_NAMES = ['organik', 'anorganik', 'B3']


def open_image(source):
    """Buka gambar dan tegakkan sesuai data rotasi (EXIF) dari kamera HP."""
    return ImageOps.exif_transpose(Image.open(source))


class WasteClassifier:
    def __init__(self, model_path=MODEL_PATH, class_names_path=CLASS_NAMES_PATH):
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_path, providers=['CPUExecutionProvider'], sess_options=options
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape
        self.output_name = self.session.get_outputs()[0].name

        if os.path.exists(class_names_path):
            with open(class_names_path, 'rb') as f:
                self.class_names = list(pickle.load(f))
        else:
            self.class_names = list(DEFAULT_CLASS_NAMES)

    def preprocess(self, image):
        """Ubah gambar PIL menjadi batch 224x224 RGB dengan nilai 0 sampai 1."""
        pixels = np.array(image.convert('RGB'))
        pixels = cv2.resize(pixels, (224, 224)).astype(np.float32) / 255.0
        if self.input_shape[1] == 3:  # model channels-first
            pixels = np.transpose(pixels, (2, 0, 1))
        return np.expand_dims(pixels, axis=0)

    def predict(self, image):
        batch = self.preprocess(image)

        start_time = time.time()
        probs = self.session.run([self.output_name], {self.input_name: batch})[0][0]
        inference_time = time.time() - start_time

        if len(probs) != len(self.class_names):
            raise ValueError(
                f"Model punya {len(probs)} kelas, label ada {len(self.class_names)}"
            )

        # Softmax jika output model belum berupa probabilitas
        if not np.allclose(np.sum(probs), 1.0, atol=1e-3):
            exp = np.exp(probs - np.max(probs))
            probs = exp / np.sum(exp)

        ranked = sorted(
            (
                {'class': name, 'probability': float(prob), 'index': i}
                for i, (name, prob) in enumerate(zip(self.class_names, probs))
            ),
            key=lambda p: p['probability'],
            reverse=True,
        )
        return {
            'predicted_class': ranked[0]['class'],
            'confidence': min(ranked[0]['probability'], 1.0),
            'all_predictions': ranked,
            'inference_time': inference_time,
        }
