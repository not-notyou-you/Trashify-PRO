# test_import.py - Test imports
print("Testing imports...")

try:
    import prediction
    print("✅ prediction.py imported successfully")
    
    # Test functions
    from prediction import predict_image, get_classifier
    print("✅ Functions imported successfully")
    
    # Test classifier creation
    classifier = get_classifier()
    print("✅ Classifier created successfully")
    
    # Test with dummy image
    import numpy as np
    dummy_img = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    
    result = classifier.predict(dummy_img)
    print(f"✅ Prediction test successful")
    print(f"   Predicted: {result['predicted_class']}")
    print(f"   Confidence: {result['confidence']:.2%}")
    
except Exception as e:
    print(f"❌ Import error: {e}")
    import traceback
    traceback.print_exc()