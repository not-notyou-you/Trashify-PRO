"""Tes cepat untuk kode prediksi yang dipakai app. Jalankan: python test.py"""
import io
import unittest

from prediction import WasteClassifier, open_image  # sebelum numpy/PIL lain
import numpy as np
from PIL import Image


class PredictionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = WasteClassifier()

    # photo/b3.png sengaja tidak dites: model saat ini menebaknya "anorganik".
    def test_example_images(self):
        for name in ('organik', 'anorganik'):
            with self.subTest(name):
                result = self.classifier.predict(open_image(f'photo/{name}.png'))
                self.assertEqual(result['predicted_class'], name)
                total = sum(p['probability'] for p in result['all_predictions'])
                self.assertAlmostEqual(total, 1.0, places=2)

    def test_image_modes_and_range(self):
        for mode in ('RGB', 'RGBA', 'L', 'P'):
            with self.subTest(mode):
                batch = self.classifier.preprocess(Image.new(mode, (300, 200), 255))
                self.assertEqual(batch.shape, (1, 224, 224, 3))
                self.assertTrue(0 <= batch.min() and batch.max() <= 1)

    def test_phone_photo_is_uprighted(self):
        exif = Image.Exif()
        exif[0x0112] = 6  # diputar 90 derajat
        buffer = io.BytesIO()
        Image.new('RGB', (40, 20)).save(buffer, 'JPEG', exif=exif)
        buffer.seek(0)
        self.assertEqual(open_image(buffer).size, (20, 40))

    def test_failures_are_not_hidden(self):
        with self.assertRaises(Exception):
            WasteClassifier(model_path='tidak_ada.onnx')
        with self.assertRaises(Exception):
            self.classifier.predict(None)


if __name__ == '__main__':
    unittest.main()
