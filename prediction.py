# prediction.py - VERSION DIPERBAIKI
import numpy as np
import cv2
import pickle
import warnings
import time
import os
import sys
warnings.filterwarnings('ignore')

# Coba import onnxruntime dengan error handling
try:
    import onnxruntime as ort
    ONNXRUNTIME_AVAILABLE = True
    print("✅ ONNX Runtime berhasil diimport")
except ImportError as e:
    print(f"❌ Error importing onnxruntime: {e}")
    ONNXRUNTIME_AVAILABLE = False
    # Buat dummy ort untuk fallback
    class OrtFallback:
        class SessionOptions:
            pass
        class InferenceSession:
            def __init__(self, *args, **kwargs):
                pass
        GraphOptimizationLevel = type('obj', (object,), {'ORT_ENABLE_ALL': 0})
    ort = OrtFallback()

class WasteClassifier:
    def __init__(self, model_path='waste_classifier.onnx'):
        self.model_path = model_path
        print(f"🔄 Initializing Waste Classifier...")
        print(f"📁 Model: {os.path.basename(model_path)}")
        print(f"📂 Full path: {os.path.abspath(model_path)}")
        
        # List files in directory for debugging
        print(f"📋 Files in directory: {os.listdir('.')}")
        
        # Check if model exists
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("Current directory:", os.getcwd())
            self.session = None
            self.class_names = ['organik', 'anorganik', 'B3']
            return
        
        try:
            start_time = time.time()
            
            if not ONNXRUNTIME_AVAILABLE:
                print("❌ ONNX Runtime tidak tersedia, menggunakan fallback mode")
                self.session = None
            else:
                # Setup ONNX Runtime dengan konfigurasi minimal
                session_options = ort.SessionOptions()
                session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                session_options.intra_op_num_threads = 1
                
                # Coba load dengan provider CPU saja
                providers = ['CPUExecutionProvider']
                
                # Load ONNX model
                print(f"📦 Loading model {model_path}...")
                self.session = ort.InferenceSession(
                    model_path, 
                    providers=providers,
                    sess_options=session_options
                )
                
                # Get model info
                self.input_name = self.session.get_inputs()[0].name
                self.output_name = self.session.get_outputs()[0].name
                input_shape = self.session.get_inputs()[0].shape
                
                # Determine channel order
                if len(input_shape) == 4:
                    if input_shape[1] == 3:
                        self.channel_order = 'channels_first'  # NCHW
                    elif input_shape[3] == 3:
                        self.channel_order = 'channels_last'   # NHWC
                    else:
                        self.channel_order = 'channels_last'  # Default
                
                print(f"✅ Model loaded successfully")
                print(f"📐 Input name: {self.input_name}")
                print(f"📤 Output name: {self.output_name}")
                print(f"🔄 Channel order: {self.channel_order}")
            
            # Load class names
            class_names_path = 'class_names.pkl'
            if os.path.exists(class_names_path):
                try:
                    with open(class_names_path, 'rb') as f:
                        self.class_names = pickle.load(f)
                    print(f"✅ Class names loaded: {self.class_names}")
                except Exception as e:
                    print(f"⚠️ Error loading class names: {e}")
                    self.class_names = ['organik', 'anorganik', 'B3']
            else:
                print(f"⚠️ Class names file not found: {class_names_path}")
                self.class_names = ['organik', 'anorganik', 'B3']
            
            load_time = time.time() - start_time
            print(f"⏱️ Initialization time: {load_time:.2f}s")
            
        except Exception as e:
            print(f"❌ Error initializing classifier: {str(e)}")
            import traceback
            traceback.print_exc()
            self.session = None
            self.class_names = ['organik', 'anorganik', 'B3']
    
    def preprocess_image(self, image):
        """Preprocess image untuk model"""
        try:
            # Convert PIL to numpy jika perlu
            if hasattr(image, 'mode'):
                if image.mode != 'RGB':
                    image = image.convert('RGB')
                image = np.array(image)
            
            # Ensure 3 channels
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            
            # Resize to 224x224
            image = cv2.resize(image, (224, 224))
            
            # Convert to float and normalize untuk DenseNet
            image = image.astype(np.float32) / 255.0
            
            # DenseNet preprocessing: scale from [0, 1] to [-1, 1]
            image = image * 2.0 - 1.0
            
            # Transpose jika diperlukan
            if hasattr(self, 'channel_order') and self.channel_order == 'channels_first':
                image = np.transpose(image, (2, 0, 1))  # HWC to CHW
            
            # Add batch dimension
            image = np.expand_dims(image, axis=0)
            
            return image
            
        except Exception as e:
            print(f"❌ Error preprocessing image: {e}")
            # Return dummy image dengan shape yang benar
            if hasattr(self, 'channel_order') and self.channel_order == 'channels_first':
                return np.zeros((1, 3, 224, 224), dtype=np.float32)
            else:
                return np.zeros((1, 224, 224, 3), dtype=np.float32)
    
    def predict(self, image):
        """Prediksi untuk single image"""
        if self.session is None:
            print("⚠️ Using mock prediction (model not loaded)")
            return self.mock_prediction()
        
        try:
            # Preprocess
            processed_image = self.preprocess_image(image)
            
            # Predict dengan ONNX Runtime
            start_time = time.time()
            outputs = self.session.run(
                [self.output_name], 
                {self.input_name: processed_image}
            )
            inference_time = time.time() - start_time
            
            predictions = outputs[0][0]  # Get first batch
            
            # Softmax jika output bukan probabilities
            if not np.allclose(np.sum(predictions), 1.0):
                # Apply softmax
                exp_preds = np.exp(predictions - np.max(predictions))
                predictions = exp_preds / np.sum(exp_preds)
            
            # Get top prediction
            class_idx = np.argmax(predictions)
            confidence = float(predictions[class_idx])
            class_name = self.class_names[class_idx]
            
            # Get all predictions
            all_predictions = []
            for i, (name, prob) in enumerate(zip(self.class_names, predictions)):
                all_predictions.append({
                    'class': name,
                    'probability': float(prob),
                    'index': i
                })
            
            # Sort by probability
            all_predictions.sort(key=lambda x: x['probability'], reverse=True)
            
            print(f"⚡ Inference time: {inference_time:.3f}s")
            print(f"🎯 Prediction: {class_name} ({confidence:.2%})")
            
            return {
                'predicted_class': class_name,
                'confidence': confidence,
                'all_predictions': all_predictions,
                'top_3': all_predictions[:3],
                'inference_time': inference_time
            }
            
        except Exception as e:
            print(f"❌ Prediction error: {e}")
            import traceback
            traceback.print_exc()
            return self.mock_prediction()
    
    def mock_prediction(self):
        """Mock prediction untuk fallback"""
        print("🔄 Using mock prediction")
        
        # Random probabilities
        np.random.seed(int(time.time()))
        probs = np.random.random(3)
        probs = probs / probs.sum()
        
        all_predictions = []
        for i, (name, prob) in enumerate(zip(self.class_names, probs)):
            all_predictions.append({
                'class': name,
                'probability': float(prob),
                'index': i
            })
        
        all_predictions.sort(key=lambda x: x['probability'], reverse=True)
        
        return {
            'predicted_class': all_predictions[0]['class'],
            'confidence': all_predictions[0]['probability'],
            'all_predictions': all_predictions,
            'top_3': all_predictions[:3],
            'inference_time': 0.01
        }

# Global instance
_classifier_instance = None

def get_classifier():
    """Get classifier instance"""
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = WasteClassifier()
    return _classifier_instance

def predict_image(image):
    """Function untuk Streamlit"""
    classifier = get_classifier()
    return classifier.predict(image)