import base64
import os
import sys
from io import BytesIO

import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from icons import LOGO_SVG, icon, logo

st.set_page_config(
    page_title="Trashify Pro MAX",
    page_icon=LOGO_SVG,
    layout="wide",
    initial_sidebar_state="auto",
)

# Warna tema sebelum ada sampah yang terdeteksi.
NEUTRAL = '#ffffff'

# Warna mengikuti warna tempat sampah: hijau organik, kuning anorganik, merah B3.
CATEGORIES = {
    'organik': {
        'title': 'Organic', 'label': 'Organik', 'color': '#00ff00', 'photo': 'photo/organik.png',
        'examples': ['Food scraps', 'Leaves', 'Wood'],
        'guide_title': 'Usually compostable',
        'guide': ['Remove plastic, stickers and other non-organic parts',
                  'Compost it or put it in the organic bin',
                  'Keep it apart from dry recyclables'],
    },
    'anorganik': {
        'title': 'Inorganic', 'label': 'Anorganik', 'color': '#ffff00', 'photo': 'photo/anorganik.png',
        'examples': ['Plastic', 'Metal', 'Glass'],
        'guide_title': 'Often recyclable',
        'guide': ['Empty, rinse and dry it first',
                  'Sort by material: plastic, metal, glass',
                  'Check what your local waste bank or recycler accepts'],
    },
    'B3': {
        'title': 'Hazardous', 'label': 'B3', 'color': '#ff0000', 'photo': 'photo/b3.png',
        'examples': ['Batteries', 'Electronics', 'Chemicals', 'Medical waste'],
        'guide_title': 'Needs special handling',
        'guide': ['Do not mix it with household waste, burn it or pour it down a drain',
                  'Keep it closed, in its original container if possible',
                  'Take it to a hazardous waste (B3) collection point'],
    },
}

if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None
# Kategori terakhir yang terdeteksi. Menentukan warna dan glow seluruh app, dan
# tetap tersimpan saat pengguna mengganti gambar atau menu.
if 'last_category' not in st.session_state:
    st.session_state.last_category = None


def accent_color():
    last = st.session_state.last_category
    return CATEGORIES[last]['color'] if last else NEUTRAL


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def heading(icon_name, text):
    html(f'<div class="section">{icon(icon_name, accent_color(), 22)}<span>{text}</span></div>')


def bullets(items):
    return '<ul>' + ''.join(f'<li>{item}</li>' for item in items) + '</ul>'


def theme_css(accent):
    r, g, b = (int(accent[i:i + 2], 16) for i in (1, 3, 5))
    glow = f'rgba({r}, {g}, {b}, '
    return f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@700;900&display=swap');
.stApp {{ background: radial-gradient(ellipse 90% 60% at 60% 0%, {glow}.10), transparent), #0a0a0a; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #101010; border-right: 1px solid {glow}.45); box-shadow: 0 0 24px {glow}.18); }}
.block-container {{ padding-top: 3rem; max-width: 1200px; }}
.brand {{ display: flex; align-items: center; gap: 1.1rem; padding-bottom: 1.4rem; margin-bottom: 1rem; border-bottom: 2px solid {accent}; box-shadow: 0 14px 18px -16px {accent}; }}
.brand > img, .side-brand > img {{ border-radius: 22%; box-shadow: 0 0 18px {glow}.6); }}
.brand-name {{ font-family: 'Orbitron', sans-serif; font-weight: 900; font-size: 2.2rem; line-height: 1.2; color: {accent}; text-shadow: 0 0 8px {glow}.7), 0 0 26px {glow}.55); letter-spacing: 2px; }}
.brand-status {{ font-family: 'Orbitron', sans-serif; font-weight: 700; font-size: .85rem; letter-spacing: 1px; color: {accent}; text-shadow: 0 0 10px {glow}.7); margin-top: .5rem; }}
.brand-sub {{ color: #b3b3b3; font-size: 1.05rem; margin-top: .25rem; }}
.side-brand {{ display: flex; align-items: center; gap: .7rem; font-family: 'Orbitron', sans-serif; font-weight: 700; color: {accent}; text-shadow: 0 0 10px {glow}.7); margin-bottom: 1rem; }}
.section img {{ filter: drop-shadow(0 0 5px {accent}); }}
.section {{ display: flex; align-items: center; gap: .6rem; font-size: 1.25rem; font-weight: 600; color: #ffffff; margin: .8rem 0 .4rem; }}
.card {{ background: rgba(20, 20, 20, .9); border: 1px solid {glow}.45); box-shadow: 0 0 16px {glow}.16); border-radius: 10px; padding: 1.1rem 1.25rem; margin-bottom: .8rem; color: #e0e0e0; }}
.card ul, .card ol {{ margin: .5rem 0 0; padding-left: 1.2rem; }}
.card li {{ margin: .25rem 0; }}
.card-title {{ display: flex; align-items: center; gap: .6rem; font-weight: 600; font-size: 1.05rem; color: #ffffff; }}
.muted {{ color: #b3b3b3; font-size: .9rem; }}
.card.hero {{ border: 2px solid {accent}; box-shadow: 0 0 26px {glow}.5); }}
.hero img {{ filter: drop-shadow(0 0 8px {accent}); }}
.hero .result-name, .hero .result-score {{ font-family: 'Orbitron', sans-serif; color: {accent}; text-shadow: 0 0 14px {glow}.65); }}
.hero .result-score .muted {{ font-family: 'Source Sans Pro', sans-serif; text-shadow: none; }}
.result-name {{ font-size: 1.6rem; font-weight: 700; line-height: 1.2; }}
.result {{ display: flex; align-items: center; gap: 1rem; }}
.result-score {{ margin-left: auto; text-align: right; font-size: 1.6rem; font-weight: 700; line-height: 1.2; }}
.spec {{ display: flex; justify-content: space-between; gap: 1rem; padding: .5rem 0; border-bottom: 1px solid #2c2c2c; }}
.spec:last-child {{ border-bottom: 0; }}
.spec span:first-child {{ color: #b3b3b3; }}
.spec span:last-child {{ text-align: right; }}
.member {{ text-align: center; margin-bottom: 1.2rem; }}
.member img, .no-photo {{ width: 120px; height: 120px; border-radius: 50%; object-fit: cover; border: 2px solid {accent}; box-shadow: 0 0 18px {glow}.55); }}
[data-testid="baseButton-primary"] {{ background: #000; color: {accent}; border: 2px solid {accent}; box-shadow: 0 0 14px {glow}.5); }}
[data-testid="baseButton-primary"]:hover, [data-testid="baseButton-primary"]:focus {{ background: {accent}; color: {'#fff' if accent == '#ff0000' else '#000'}; border-color: {accent}; }}
[data-testid="stFileUploaderDropzone"] {{ background: #141414; border: 1px dashed {glow}.6); }}
.no-photo {{ display: inline-flex; align-items: center; justify-content: center; color: #b3b3b3; font-size: .8rem; }}
.member-name {{ font-weight: 600; margin-top: .6rem; color: #ffffff; }}
@media (max-width: 640px) {{ .brand-name {{ font-size: 1.5rem; }} .result-name, .result-score {{ font-size: 1.2rem; }} }}
</style>"""


@st.cache_resource
def load_classifier():
    from prediction import WasteClassifier
    return WasteClassifier()


def clear_result():
    st.session_state.prediction_result = None


def load_upload(source):
    from prediction import open_image
    try:
        return open_image(source)
    except Exception as e:
        print(f"Cannot read image: {e}")
        st.error("This image cannot be read. Please try another file.")
        return None


def analyze(image):
    try:
        with st.spinner("Analyzing image..."):
            result = classifier.predict(image)
    except Exception as e:
        print(f"Prediction error: {e}")
        clear_result()
        st.error("Analysis failed. No result is available for this image.")
        return
    st.session_state.prediction_result = result
    st.session_state.last_category = result['predicted_class']
    st.rerun()


def render_categories():
    heading('bin', 'What it recognizes')
    for key, cat in CATEGORIES.items():
        html(f'<div class="card"><div class="card-title">{icon(key, cat["color"], 28)}'
             f'<span>{cat["title"]} ({cat["label"]})</span></div>'
             f'<div class="muted" style="margin-top:.4rem">For example: {", ".join(cat["examples"]).lower()}</div></div>')


def render_results(result):
    key = result['predicted_class']
    cat = CATEGORIES[key]

    heading('result', 'Result')
    html(f'<div class="card hero"><div class="result">{icon(key, cat["color"], 44)}'
         f'<div><div class="result-name">{cat["title"]}</div>'
         f'<div class="muted">{cat["label"]}</div></div>'
         f'<div class="result-score">{result["confidence"]:.1%}<div class="muted" style="font-weight:400">model confidence</div></div>'
         f'</div></div>')

    heading('bin', 'How to dispose of it')
    html(f'<div class="card"><div class="card-title">{cat["guide_title"]}</div>{bullets(cat["guide"])}</div>')
    st.caption("This is an automatic estimate and can be wrong, even at high confidence. "
               "If the item may be hazardous, follow its label and treat it as B3.")

    heading('chart', 'Score per category')
    # Plotly menggambar batang mendatar dari bawah, jadi urutannya dibalik.
    rows = result['all_predictions'][::-1]
    fig = go.Figure(go.Bar(
        x=[p['probability'] for p in rows],
        y=[CATEGORIES[p['class']]['title'] for p in rows],
        text=[f"{p['probability']:.1%}" for p in rows],
        textposition='outside',
        cliponaxis=False,
        orientation='h',
        marker_color=[CATEGORIES[p['class']]['color'] for p in rows],
        hoverinfo='skip',
    ))
    fig.update_layout(
        template='plotly_dark',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e0e0e0', size=14),
        xaxis=dict(visible=False, range=[0, 1.15]),
        yaxis=dict(ticksuffix='  '),
        margin=dict(l=0, r=10, t=5, b=5),
        height=150,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, config={'displayModeBar': False})
    st.caption(f"Analyzed in {result['inference_time']:.2f} s")


def image_panel(image, caption):
    st.image(image, caption=caption, use_column_width=True)
    col_analyze, col_reset = st.columns(2)
    with col_analyze:
        if st.button("Analyze image", use_container_width=True, type="primary"):
            analyze(image)
    with col_reset:
        if st.button("Clear result", use_container_width=True, disabled=st.session_state.prediction_result is None):
            clear_result()
            st.session_state.last_category = None
            st.rerun()


def member_card(member):
    try:
        img = Image.open(member['photo']).convert('RGB')
        img.thumbnail((240, 240), Image.Resampling.LANCZOS)
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=88)
        photo = (f'<img src="data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode()}" '
                 f'alt="{member["name"]}">')
    except Exception as e:
        print(f"Cannot load team photo: {e}")
        photo = '<div class="no-photo">No photo</div>'
    html(f'<div class="member">{photo}<div class="member-name">{member["name"]}</div>'
         f'<div class="muted">{member["nim"]}</div></div>')


classifier = None
with st.spinner("Loading model..."):
    try:
        classifier = load_classifier()
    except Exception as e:
        print(f"Error loading model: {e}")

last_category = st.session_state.last_category
status = ''
if last_category:
    last = CATEGORIES[last_category]
    label = last['title'] + (' (B3)' if last_category == 'B3' else '')
    status = f'<div class="brand-status">Last detected: {label}</div>'
html(theme_css(accent_color()))
html(f'<div class="brand">{logo(64)}<div><div class="brand-name">Trashify Pro MAX</div>'
     f'<div class="brand-sub">Sort waste from a photo: organic, inorganic or hazardous (B3)</div>{status}</div></div>')

if classifier is None:
    st.error("The model could not be loaded, so analysis is unavailable. Please try again later.")

with st.sidebar:
    html(f'<div class="side-brand">{logo(36)}<span>Trashify</span></div>')
    mode = st.radio(
        "Menu",
        ["Upload image", "Camera", "About the system", "Team"],
        on_change=clear_result,
    )
    st.markdown("---")
    st.caption("Model ready" if classifier else "Model unavailable")

if mode in ("Upload image", "Camera"):
    col_input, col_output = st.columns(2, gap="large")

    with col_input:
        if mode == "Upload image":
            heading('upload', 'Upload an image')
            source = st.file_uploader("One waste item per photo works best", type=['jpg', 'jpeg', 'png'],
                                      on_change=clear_result)
        else:
            heading('camera', 'Take a photo')
            source = st.camera_input("One waste item per photo works best", on_change=clear_result)

        image = load_upload(source) if source and classifier else None
        if image:
            image_panel(image, "Image to analyze")

    with col_output:
        if st.session_state.prediction_result:
            render_results(st.session_state.prediction_result)
        else:
            render_categories()

elif mode == "About the system":
    col_model, col_steps = st.columns(2, gap="large")

    with col_model:
        heading('chip', 'Model')
        specs = [('Architecture', 'DenseNet121'), ('Categories', 'Organic, inorganic, hazardous (B3)'),
                 ('Input', '224 × 224 pixels, RGB'), ('Runs on', 'ONNX Runtime, CPU')]
        if os.path.exists('waste_classifier.onnx'):
            specs.append(('File size', f"{os.path.getsize('waste_classifier.onnx') / 1e6:.0f} MB"))
        html('<div class="card">' + ''.join(
            f'<div class="spec"><span>{name}</span><span>{value}</span></div>' for name, value in specs) + '</div>')

    with col_steps:
        heading('steps', 'How it works')
        html('<div class="card"><ol style="margin-top:0">'
             '<li>The photo is turned upright and converted to RGB</li>'
             '<li>It is resized to 224 × 224 and pixel values are scaled to 0–1</li>'
             '<li>DenseNet121 scores each of the three categories</li>'
             '<li>The highest score becomes the result</li></ol></div>')
        heading('B3', 'Limits')
        html('<div class="card">' + bullets([
            'It always picks one of the three categories, even if the photo shows no waste',
            'The angle and background of the photo can change the result',
            'Hazardous items can be missed, so always check the label',
        ]).replace('<ul>', '<ul style="margin-top:0">') + '</div>')

    with st.expander("Technical details"):
        st.write(f"Python: {sys.version.split()[0]}")
        st.write(f"Streamlit: {st.__version__}")
        if classifier:
            st.write(f"Model labels: {', '.join(classifier.class_names)}")

else:
    heading('team', 'Development team')
    team_members = [
        {"name": "Kimberly Lvina", "nim": "00000095334", "photo": "photo/kim.jpg"},
        {"name": "Muhammad Faiq Hakim Ulinnuha", "nim": "00000110782", "photo": "photo/hakim.jpg"},
        {"name": "Kevin Luckianto", "nim": "00000097436", "photo": "photo/kevin.jpg"},
        {"name": "Nicholas Fedrick Marveji", "nim": "00000096847", "photo": "photo/nic.jpg"},
        {"name": "Emalta Nathanael Kereh", "nim": "00000096137", "photo": "photo/malta.jpg"},
    ]
    for col, member in zip(st.columns(len(team_members)), team_members):
        with col:
            member_card(member)

    heading('image', 'Example images')
    for col, (key, cat) in zip(st.columns(3), CATEGORIES.items()):
        with col:
            html(f'<div class="card-title" style="margin-bottom:.5rem">{icon(key, cat["color"])}<span>{cat["title"]}</span></div>')
            if os.path.exists(cat['photo']):
                st.image(cat['photo'], use_column_width=True)
            else:
                st.caption("Image not found")

st.markdown("---")
st.caption("Trashify Pro MAX © 2025")
