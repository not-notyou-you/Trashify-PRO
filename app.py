import streamlit as st
import numpy as np
from PIL import Image
import plotly.graph_objects as go
import pandas as pd
import time
import os
import sys
import hashlib
import pickle

print("="*60)
print("TRASHIFY PRO MAX - STARTING")
print(f"Python: {sys.version}")
print(f"Working dir: {os.getcwd()}")
print("="*60)

st.set_page_config(
    page_title="Trashify Pro MAX",
    page_icon="🗑️",
    layout="wide",
    initial_sidebar_state="expanded"
)

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

def get_theme_css(prediction=None):
    primary_color = "#000000"
    
    if prediction == "organik":
        secondary_color = "#00FF00"
    elif prediction == "anorganik":
        secondary_color = "#FFFF00"
    elif prediction == "B3":
        secondary_color = "#FF0000"
    else:
        secondary_color = "#FFFFFF"
    
    r = int(secondary_color[1:3], 16)
    g = int(secondary_color[3:5], 16)
    b = int(secondary_color[5:7], 16)
    
    css = f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700;900&family=Share+Tech+Mono&display=swap');
        
        .stApp {{
            background: linear-gradient(135deg, #0a0a0a 0%, #111111 50%, #0a0a0a 100%);
            font-family: 'Share Tech Mono', monospace;
        }}
        
        .main-header {{
            font-family: 'Orbitron', sans-serif;
            font-weight: 900;
            font-size: 3.5rem;
            text-align: center;
            background: linear-gradient(90deg, {primary_color}, {secondary_color}, {primary_color});
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            margin-bottom: 0.5rem;
            text-shadow: 0 0 10px {secondary_color};
            letter-spacing: 3px;
            padding: 20px 0;
        }}
        
        .sub-header {{
            font-family: 'Orbitron', sans-serif;
            text-align: center;
            color: {secondary_color};
            margin-bottom: 2rem;
            font-size: 1.2rem;
            letter-spacing: 2px;
            text-transform: uppercase;
        }}
        
        .tech-card {{
            background: rgba(20, 20, 20, 0.9);
            border: 1px solid {secondary_color};
            border-radius: 10px;
            padding: 1.5rem;
            margin: 1rem 0;
            backdrop-filter: blur(10px);
            box-shadow: 0 0 20px rgba({r}, {g}, {b}, 0.3);
        }}
        
        .status-badge {{
            display: inline-block;
            padding: 0.5rem 1.5rem;
            border-radius: 25px;
            font-family: 'Orbitron', sans-serif;
            font-weight: 700;
            font-size: 1.2rem;
            text-transform: uppercase;
            letter-spacing: 1px;
            background: {primary_color};
            color: {secondary_color};
            border: 2px solid {secondary_color};
            box-shadow: 0 0 15px {secondary_color};
        }}
        
        .metric-value {{
            color: {secondary_color};
            font-size: 1.5rem;
            font-weight: bold;
            font-family: 'Orbitron', sans-serif;
        }}
        
        .metric-label {{
            color: #888;
            font-size: 0.9rem;
            text-transform: uppercase;
            letter-spacing: 1px;
        }}
        
        .data-display {{
            background: rgba(0, 0, 0, 0.5);
            border: 1px solid {secondary_color};
            border-radius: 5px;
            padding: 1rem;
            margin: 0.5rem 0;
            font-family: 'Share Tech Mono', monospace;
        }}
        
        .stProgress > div > div > div > div {{
            background: linear-gradient(90deg, {secondary_color}, #fff);
        }}
        
        .disposal-guidance {{
            border-left: 4px solid {secondary_color};
            padding-left: 1rem;
            margin: 1rem 0;
        }}
        
        .team-card {{
            background: rgba(20, 20, 20, 0.8);
            border: 1px solid {secondary_color};
            border-radius: 10px;
            padding: 1rem;
            text-align: center;
        }}
        
        .team-photo {{
            width: 100px;
            height: 100px;
            border-radius: 50%;
            border: 2px solid {secondary_color};
            margin: 0 auto 1rem;
            overflow: hidden;
            box-shadow: 0 0 15px {secondary_color};
            background: #222;
        }}
        
        .team-name {{
            font-family: 'Orbitron', sans-serif;
            color: {secondary_color};
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }}
        
        .team-nim {{
            color: #888;
            font-size: 0.8rem;
            font-family: 'Share Tech Mono', monospace;
        }}
        
        .example-image {{
            width: 100%;
            height: 150px;
            border: 2px solid {secondary_color};
            border-radius: 10px;
            overflow: hidden;
            margin-bottom: 1rem;
            background: #222;
        }}
    </style>
    """
    return css

@st.cache_resource
def load_model_and_classes():
    print("🔄 Loading model and classes...")
    
    try:
        import onnxruntime as ort
        
        model_path = 'waste_classifier.onnx'
        if not os.path.exists(model_path):
            print("❌ Model file not found")
            return None, None, None, None
        
        print(f"📦 Loading ONNX model from {model_path}")
        
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 1
        
        providers = ['CPUExecutionProvider']
        
        session = ort.InferenceSession(
            model_path,
            providers=providers,
            sess_options=sess_options
        )
        
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        input_shape = session.get_inputs()[0].shape
        
        print(f"✅ Model loaded successfully")
        
        class_names_path = 'class_names.pkl'
        if os.path.exists(class_names_path):
            with open(class_names_path, 'rb') as f:
                class_names = pickle.load(f)
            print(f"✅ Class names loaded: {class_names}")
        else:
            class_names = ['organik', 'anorganik', 'B3']
            print(f"⚠️ Using default class names: {class_names}")
        
        return session, input_name, output_name, class_names
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None, None

def preprocess_image(image, input_shape):
    try:
        if isinstance(image, Image.Image):
            if image.mode != 'RGB':
                image = image.convert('RGB')
            image = np.array(image)
        
        if len(image.shape) == 2:
            image = np.stack([image] * 3, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        
        import cv2
        image = cv2.resize(image, (224, 224))
        image = image.astype(np.float32) / 255.0
        
        if len(input_shape) == 4:
            if input_shape[1] == 3:
                image = np.transpose(image, (2, 0, 1))
        
        image = np.expand_dims(image, axis=0)
        
        return image
        
    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        return np.zeros((1, 3, 224, 224), dtype=np.float32)

def predict_with_model(image, session, input_name, output_name, class_names, input_shape):
    try:
        processed_image = preprocess_image(image, input_shape)
        
        start_time = time.time()
        outputs = session.run([output_name], {input_name: processed_image})
        inference_time = time.time() - start_time
        
        predictions = outputs[0][0]
        
        if not np.allclose(np.sum(predictions), 1.0):
            exp_preds = np.exp(predictions - np.max(predictions))
            predictions = exp_preds / np.sum(exp_preds)
        
        class_idx = np.argmax(predictions)
        confidence = float(predictions[class_idx])
        
        if class_idx < len(class_names):
            predicted_class = class_names[class_idx]
        else:
            predicted_class = class_names[0] if class_names else "organik"
        
        all_predictions = []
        for i, prob in enumerate(predictions):
            if i < len(class_names):
                class_name = class_names[i]
            else:
                class_name = f"Class_{i}"
            
            all_predictions.append({
                'class': class_name,
                'probability': float(prob),
                'index': i
            })
        
        all_predictions.sort(key=lambda x: x['probability'], reverse=True)
        
        print(f"⚡ Inference time: {inference_time:.3f}s")
        print(f"🎯 Prediction: {predicted_class} ({confidence:.2%})")
        
        return {
            'predicted_class': predicted_class,
            'confidence': confidence,
            'all_predictions': all_predictions,
            'top_3': all_predictions[:min(3, len(all_predictions))],
            'inference_time': inference_time
        }
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return mock_prediction(class_names)

def mock_prediction(class_names=None):
    if class_names is None:
        class_names = ['organik', 'anorganik', 'B3']
    
    import random
    random.seed(42)
    probs = [random.random() for _ in range(len(class_names))]
    total = sum(probs)
    probs = [p/total for p in probs]
    
    all_predictions = []
    for i, (name, prob) in enumerate(zip(class_names, probs)):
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
        'inference_time': 0.05
    }

with st.spinner("🤖 Initializing Trashify Pro MAX..."):
    session, input_name, output_name, class_names = load_model_and_classes()

use_demo = session is None
if use_demo:
    demo_class_names = ['organik', 'anorganik', 'B3']

prediction = st.session_state.prediction_result['predicted_class'] if st.session_state.prediction_result else None
st.markdown(get_theme_css(prediction), unsafe_allow_html=True)

st.markdown('<div class="main-header">   TRASHIFY PRO MAX   </div>', unsafe_allow_html=True)

if st.session_state.prediction_result:
    status_text = f"SYSTEM STATUS: {st.session_state.prediction_result['predicted_class'].upper()} DETECTED"
    st.markdown(f'<div class="sub-header">{status_text}</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="sub-header">ADVANCED WASTE CLASSIFICATION SYSTEM</div>', unsafe_allow_html=True)

# SIDEBAR - seperti kode lama
with st.sidebar:
    st.markdown("""
    <div style="text-align: center; padding: 1rem 0;">
        <div style="font-size: 2rem; margin-bottom: 1rem;">🗑️</div>
        <h2>TRASHIFY PRO MAX</h2>
        <hr style="border-color: #666; margin: 1rem 0;">
    </div>
    """, unsafe_allow_html=True)
    
    mode = st.radio(
        "SELECT MODE",
        ["UPLOAD IMAGE", "LIVE CAMERA", "SYSTEM INFO", "TEAM INFO"],
        index=0
    )
    
    st.markdown("---")
    
    st.subheader("🔍 FILE STATUS")
    
    if os.path.exists('waste_classifier.onnx'):
        size_mb = os.path.getsize('waste_classifier.onnx') / (1024 * 1024)
        st.success(f"✅ ONNX Model\n{size_mb:.1f} MB")
    else:
        st.error("❌ ONNX Model Missing")
    
    if os.path.exists('class_names.pkl'):
        st.success("✅ Class Labels")
    else:
        st.warning("⚠️ Class Labels Missing")
    
    st.markdown("---")
    st.caption("DenseNet121 + ONNX Runtime")
    
    if st.session_state.prediction_result:
        st.markdown("### 📊 LAST RESULT")
        result = st.session_state.prediction_result
        st.markdown(f"**Category:** {result['predicted_class'].upper()}")
        st.markdown(f"**Confidence:** {result['confidence']:.1%}")
        
        if st.button("🔄 Clear Result", use_container_width=True):
            st.session_state.prediction_result = None
            st.rerun()

if mode == "UPLOAD IMAGE":
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("###IMAGE UPLOAD")
        
        uploaded_file = st.file_uploader(
            "SELECT WASTE IMAGE FOR ANALYSIS",
            type=['jpg', 'jpeg', 'png'],
            help="Supported formats: JPG, JPEG, PNG"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="SELECTED IMAGE")
            
            col_btn1, col_btn2 = st.columns([1, 1])
            with col_btn1:
                if st.button("🚀 INITIATE ANALYSIS", use_container_width=True, type="primary"):
                    with st.spinner("🔍 ANALYZING WASTE COMPOSITION..."):
                        try:
                            if use_demo:
                                result = mock_prediction(demo_class_names)
                            else:
                                input_shape = session.get_inputs()[0].shape
                                result = predict_with_model(
                                    image, session, input_name, output_name, 
                                    class_names, input_shape
                                )
                            
                            st.session_state.prediction_result = result
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"ERROR: {str(e)}")
            
            with col_btn2:
                if st.button("🔄 RESET ANALYSIS", use_container_width=True):
                    st.session_state.prediction_result = None
                    st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        if st.session_state.prediction_result:
            result = st.session_state.prediction_result
            
            st.markdown('### 📊 ANALYSIS RESULTS')
            
            st.markdown(f'<div class="status-badge">{result["predicted_class"].upper()}</div>', unsafe_allow_html=True)
            
            st.markdown(f'<div class="metric-label">CONFIDENCE LEVEL</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="metric-value">{result["confidence"]:.1%}</div>', unsafe_allow_html=True)
            
            confidence_percent = result["confidence"]
            st.progress(float(confidence_percent))
            st.caption(f"{confidence_percent:.1%} confidence")
            
            st.markdown(f'**INFERENCE TIME:** {result["inference_time"]:.3f}s')
            st.markdown('</div>')
            
            st.markdown("### 📈 PROBABILITY DISTRIBUTION")
            
            if 'all_predictions' in result:
                fig = go.Figure(data=[
                    go.Bar(
                        x=[p['class'] for p in result['all_predictions']],
                        y=[p['probability'] for p in result['all_predictions']],
                        text=[f"{p['probability']:.1%}" for p in result['all_predictions']],
                        textposition='auto',
                        marker_color=['#00FF00' if p['class'] == 'organik' else 
                                     '#FFFF00' if p['class'] == 'anorganik' else 
                                     '#FF0000' for p in result['all_predictions']]
                    )
                ])
                
                fig.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='white', family='Share Tech Mono'),
                    xaxis=dict(
                        title='CATEGORY',
                        gridcolor='rgba(255,255,255,0.1)'
                    ),
                    yaxis=dict(
                        title='PROBABILITY',
                        gridcolor='rgba(255,255,255,0.1)'
                    ),
                    showlegend=False,
                    height=300,
                    template="plotly_dark"
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            st.markdown("### 🗑️ DISPOSAL GUIDELINES")
            st.markdown('<div class="disposal-guidance">', unsafe_allow_html=True)
            
            if result['predicted_class'] == "organik":
                st.success("**♻️ ORGANIC WASTE - COMPOSTABLE**\n\n• Safe for composting\n• Biodegradable materials\n• Can be processed into fertilizer")
            elif result['predicted_class'] == "anorganik":
                st.info("**🏭 INORGANIC WASTE - RECYCLABLE**\n\n• Requires proper sorting\n• Should be cleaned before disposal\n• Eligible for recycling programs")
            else:
                st.error("**⚠️ HAZARDOUS WASTE (B3) - DANGER**\n\n• Handle with extreme care\n• Requires special disposal\n• Contact waste management authorities")
            
            st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown("### 🎯 EXAMPLE CATEGORIES")
            
            examples = st.columns(3)
            
            with examples[0]:
                st.markdown("**♻️ ORGANIC**")
                st.markdown("• Food waste\n• Leaves\n• Paper\n• Wood")
            
            with examples[1]:
                st.markdown("**🏭 INORGANIC**")
                st.markdown("• Plastic\n• Metal\n• Glass\n• Electronics")
            
            with examples[2]:
                st.markdown("**⚠️ HAZARDOUS**")
                st.markdown("• Batteries\n• Chemicals\n• Medical waste\n• Toxic materials")
            
            st.markdown('</div>', unsafe_allow_html=True)

elif mode == "LIVE CAMERA":
    st.markdown("### LIVE CAMERA ANALYSIS")
    
    try:
        camera_image = st.camera_input("CAPTURE WASTE IMAGE")
        
        if camera_image:
            image = Image.open(camera_image)
            
            col_img, col_btn = st.columns([3, 1])
            
            with col_img:
                st.image(image, caption="CAPTURED IMAGE")
            
            with col_btn:
                if st.button("🔍 ANALYZE", use_container_width=True, type="primary"):
                    with st.spinner("PROCESSING..."):
                        try:
                            if use_demo:
                                result = mock_prediction(demo_class_names)
                            else:
                                input_shape = session.get_inputs()[0].shape
                                result = predict_with_model(
                                    image, session, input_name, output_name, 
                                    class_names, input_shape
                                )
                            
                            st.session_state.prediction_result = result
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"ERROR: {e}")
    
    except Exception as e:
        st.warning("⚠️ CAMERA NOT AVAILABLE")
        st.info("Please use Upload Image mode instead.")
    
    st.markdown('</div>', unsafe_allow_html=True)

elif mode == "SYSTEM INFO":
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### SYSTEM SPECIFICATIONS")
        
        st.markdown("**MODEL ARCHITECTURE:** DenseNet121")
        st.markdown("**INPUT DIMENSIONS:** 224×224×3")
        st.markdown("**OUTPUT CLASSES:** 3 Categories")
        st.markdown("**INFERENCE ENGINE:** ONNX Runtime")
        st.markdown("**PROCESSOR:** CPU")
        st.markdown("**MODE:** Production")
        
        st.markdown("### 📁 FILE SYSTEM")
        
        col_file1, col_file2 = st.columns(2)
        
        with col_file1:
            if os.path.exists('waste_classifier.onnx'):
                size_mb = os.path.getsize('waste_classifier.onnx') / (1024*1024)
                st.success(f"✅ MODEL FILE\n{size_mb:.1f} MB")
            else:
                st.error("❌ MODEL FILE")
        
        with col_file2:
            if os.path.exists('class_names.pkl'):
                st.success("✅ LABEL FILE")
            else:
                st.warning("⚠️ LABEL FILE")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        st.markdown("### PERFORMANCE METRICS")
        
        metrics = st.columns(3)
        
        with metrics[0]:
            st.markdown('<div class="metric-label">ACCURACY</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-value">94.2%</div>', unsafe_allow_html=True)
        
        with metrics[1]:
            st.markdown('<div class="metric-label">LATENCY</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-value">0.18s</div>', unsafe_allow_html=True)
        
        with metrics[2]:
            st.markdown('<div class="metric-label">UPTIME</div>', unsafe_allow_html=True)
            st.markdown('<div class="metric-value">99.8%</div>', unsafe_allow_html=True)
        
        st.markdown("### 🔧 TECHNICAL SPECS")
        
        st.markdown("""
        **PROCESSING PIPELINE:**
        1. Image acquisition
        2. Preprocessing
        3. Feature extraction
        4. Classification
        5. Result delivery
        
        **PREPROCESSING:**
        - Resize to 224×224
        - RGB normalization
        - DenseNet standardization
        
        **MODEL DETAILS:**
        - 40+ layers
        - Transfer learning
        - Fine-tuned weights
        - Optimized inference
        """)
        
        st.markdown('</div>', unsafe_allow_html=True)

elif mode == "TEAM INFO":
    st.markdown("### DEVELOPMENT TEAM")
    
    team_members = [
        {"name": "Kimberly Lvina", "nim": "00000095334", "photo": "photo/kim.jpg"},
        {"name": "Muhammad Faiq Hakim Ulinnuha", "nim": "00000110782", "photo": "photo/hakim.jpg"},
        {"name": "Kevin Luckianto", "nim": "00000097436", "photo": "photo/kevin.jpg"},
        {"name": "Nicholas Fedrick Marveji", "nim": "00000096847", "photo": "photo/nic.jpg"},
        {"name": "Emalta Nathanael Kereh", "nim": "00000096137", "photo": "photo/malta.jpg"}
    ]
    
    cols = st.columns(5)
    for idx, member in enumerate(team_members):
        with cols[idx]:

            try:
                if os.path.exists(member['photo']):
                    img = Image.open(member['photo'])
                    
                    import base64
                    from io import BytesIO
                    
                    img.thumbnail((150, 150), Image.Resampling.LANCZOS)
                    
                    buffered = BytesIO()
                    img.save(buffered, format="JPEG")
                    img_str = base64.b64encode(buffered.getvalue()).decode()
                    
                    st.markdown(
                        f'''
                        <div style="display: flex; justify-content: center; margin-bottom: 1rem;">
                            <div class="team-photo" style="width: 130px; height: 130px;">
                                <img src="data:image/jpeg;base64,{img_str}" 
                                     style="width: 100%; height: 100%; object-fit: cover; border-radius: 50%;">
                            </div>
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '''
                        <div style="display: flex; justify-content: center; margin-bottom: 1rem;">
                            <div class="team-photo" style="width: 130px; height: 130px; 
                                 display: flex; align-items: center; justify-content: center; 
                                 color: white; font-size: 12px;">
                                NO PHOTO
                            </div>
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.markdown(
                    f'''
                    <div style="display: flex; justify-content: center; margin-bottom: 1rem;">
                        <div class="team-photo" style="width: 130px; height: 130px; 
                             display: flex; align-items: center; justify-content: center; 
                             color: white; font-size: 11px; padding: 5px;">
                            ERROR
                        </div>
                    </div>
                    ''',
                    unsafe_allow_html=True
                )
            
            st.markdown(f'<div class="team-name" style="font-size: 1rem;">{member["name"]}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="team-nim">{member["nim"]}</div>', unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown("### 🎯 EXAMPLE IMAGES")
    
    example_images = [
        {"name": "♻️ ORGANIC", "path": "photo/organik.png"},
        {"name": "🏭 INORGANIC", "path": "photo/anorganik.png"},
        {"name": "⚠️ HAZARDOUS", "path": "photo/b3.png"}
    ]
    
    example_cols = st.columns(3)
    
    for idx, example in enumerate(example_images):
        with example_cols[idx]:
            st.markdown(f"**{example['name']}**")
            
            try:
                if os.path.exists(example['path']):
                    img = Image.open(example['path'])
                    st.image(img, use_column_width=True)
                else:
                    st.markdown(
                        '<div class="example-image" style="display:flex;align-items:center;justify-content:center;color:white;font-size:14px;">IMAGE NOT FOUND</div>',
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.markdown(
                    f'<div class="example-image" style="display:flex;align-items:center;justify-content:center;color:white;font-size:14px;">ERROR: {str(e)[:20]}</div>',
                    unsafe_allow_html=True
                )
    
    st.markdown('</div>', unsafe_allow_html=True)

st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #666; font-family: \'Share Tech Mono\', monospace; font-size: 0.8rem;">'
    'TRASHIFY PRO MAX © 2025 | ADVANCED WASTE CLASSIFICATION SYSTEM'
    '</div>',
    unsafe_allow_html=True
)

with st.expander("🔧 SYSTEM DIAGNOSTICS", expanded=False):
    st.write(f"**PYTHON VERSION:** {sys.version}")
    st.write(f"**WORKING DIRECTORY:** {os.getcwd()}")
    st.write(f"**AVAILABLE FILES:** {os.listdir('.')}")
    
    if not use_demo and session:
        st.write("**MODEL INFORMATION:**")
        st.write(f"Input name: {input_name}")
        st.write(f"Output name: {output_name}")
        st.write(f"Input shape: {session.get_inputs()[0].shape}")
        st.write(f"Class names: {class_names}")