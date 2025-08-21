import streamlit as st
import sounddevice as sd
import wavio
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import soundfile as sf
import tempfile
import os
import time
from joblib import load
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler
import requests
import base64
import json
import time
from urllib.parse import urlencode
from keras.models import load_model

def apply_light_theme():
    st.markdown("""
    <style>
    /* ─── LAYOUT & TEXT ───────────────────────────────────────────────────────── */
    :root {
      --primary-purple: #BB86FC;
      --primary-purple-dark: #9F6DFB;
      --light-lavender: #F3E5F5;
      --lavender-hover: #E1BEE7;
      --drop-bg: #F1F8E9;
      --drop-border: #AED581;
      --drop-text: #33691E;
    }
    /* overall background/text */
    [data-testid="stAppViewContainer"],
    [data-testid="stBlock"],
    .css-18e3th9, .css-1d391kg {
        background: #FFF !important;
        color: #000 !important;
    }
    /* sidebar */
    [data-testid="stSidebar"],
    .css-1aumxhk, .css-1d391kg {
        background: #F8F9FA !important;
        color: #000 !important;
    }
    /* headings, paragraphs, list items */
    h1,h2,h3,h4,h5,h6,
    p, li,
    .stMarkdown, .stText, .stTitle, .stSubheader {
        color: #000 !important;
        opacity: 1 !important;
    }

    /* ─── PRIMARY BUTTONS ─────────────────────────────────────────────────────── */
    .stButton > button {
        background-color: var(--primary-purple) !important;
        color: #000 !important;
        border: none !important;
        border-radius: 5px !important;
        padding: 0.5rem 1.2rem !important;
        font-weight: 600 !important;
        transition: background-color 0.2s ease !important;
    }
    .stButton > button:hover {
        background-color: var(--primary-purple-dark) !important;
    }

    /* ─── UPLOAD/RECORD/SAMPLE TABS ───────────────────────────────────────────── */
    button[data-baseweb="tab"] {
        background-color: transparent !important;
        color: var(--primary-purple) !important;
        border-radius: 5px 5px 0 0 !important;
        margin-right: 0.5rem !important;
        padding: 0.4rem 1rem !important;
        transition: background-color 0.2s ease, color 0.2s ease !important;
    }
    button[data-baseweb="tab"]:hover {
        background-color: var(--light-lavender) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: var(--primary-purple) !important;
        color: #FFF !important;
    }
    button[data-baseweb="tab"][aria-selected="true"]:hover {
        background-color: var(--primary-purple) !important;
        color: #FFF !important;
    }

    /* ─── WAVEFORM/MEL/CHROMA VISUALIZATION TABS ────────────────────────────── */
    [role="tablist"] [role="tab"] {
        background: transparent !important;
        color: var(--primary-purple) !important;
        border: none !important;
        margin-right: 1rem !important;
        padding: 0.5rem 1rem !important;
        border-radius: 5px 5px 0 0 !important;
        transition: background-color 0.2s ease !important;
    }
    [role="tablist"] [role="tab"]:hover {
        background-color: var(--light-lavender) !important;
    }
    [role="tablist"] [role="tab"][aria-selected="true"] {
        background-color: var(--primary-purple) !important;
        color: #FFF !important;
        font-weight: 600 !important;
    }

    /* ─── FILE UPL OADER DROPZONE & “Browse files” ───────────────────────────── */
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--drop-bg) !important;
        border: 2px dashed var(--drop-border) !important;
        border-radius: 8px !important;
        padding: 1.5rem !important;
        color: var(--drop-text) !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: var(--primary-purple) !important;
        color: #000 !important;
        border: none !important;
        border-radius: 5px !important;
        padding: 0.5rem 1rem !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: var(--primary-purple-dark) !important;
    }
    /* helper text underneath “Drag and drop” */
    [data-testid="stFileUploaderDropzone"] small,
    [data-testid="stFileUploaderDropzone"] p,
    [data-testid="stFileUploaderDropzone"] span {
        color: var(--drop-text) !important;
        opacity: 1 !important;
    }

    /* ─── CUSTOM TABLES ────────────────────────────────────────────────────── */
    .custom-container { background: #FFF !important; }
    .custom-table {
        width: 100% !important;
        background: #FFF !important;
        color: #000 !important;
        border-collapse: collapse !important;
    }
    .custom-table th, .custom-table td {
        padding: 12px !important;
        border-bottom: 1px solid #DDD !important;
    }
    .custom-table tr:hover {
        background: #F1F1F1 !important;
    }

    /* ─── GENRE PILLS ─────────────────────────────────────────────────────── */
    .genre-container { display: flex; flex-wrap: wrap; gap: 12px; }
    .genre-pill {
        background-color: var(--primary-purple) !important;
        color: #000 !important;
        font-weight: 600 !important;
        padding: 10px 20px !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1) !important;
        transition: background-color 0.2s ease !important;
    }
    .genre-pill:hover {
        background-color: var(--primary-purple-dark) !important;
    }

    /* ─── CHARTS / MEDIA BACKGROUNDS ───────────────────────────────────────── */
    .stPlotlyChart, .stImage > img, .stAudio {
        background: #FFF !important;
    }

    /* ─── ALERT BOXES ───────────────────────────────────────────────────────── */
    [data-testid="stInfo"],
    [data-testid="stWarning"],
    [data-testid="stError"] {
        color: #000 !important;
    }
    footer { background: transparent !important; }
    
    .genre-header {
        margin-bottom: 1.5rem !important;
      }
    </style>
    """, unsafe_allow_html=True)


class SpotifyAPI:
    def __init__(self, client_id, client_secret):
        self.client_id = client_id
        self.client_secret = client_secret

    def get_token(self):
        """Always fetch a new Spotify API token"""
        auth_str = f"{self.client_id}:{self.client_secret}"
        b64_auth_str = base64.b64encode(auth_str.encode()).decode()

        headers = {
            "Authorization": f"Basic {b64_auth_str}",
            "Content-Type": "application/x-www-form-urlencoded"
        }

        data = {
            "grant_type": "client_credentials"
        }

        try:
            response = requests.post("https://accounts.spotify.com/api/token", headers=headers, data=data)
            response.raise_for_status()
            access_token = response.json().get("access_token")
            return access_token
        except Exception as e:
            st.error(f"Error fetching Spotify token: {e}")
            return None

    def search_by_genre(self, genre, limit = 5):
        """Search for tracks based on genre"""
        token = self.get_token()
        if not token:
            return []

        genre_map = {
            "blues": "blues",
            "classical": "classical",
            "country": "country",
            "disco": "disco",
            "hiphop": "hip-hop",
            "jazz": "jazz",
            "metal": "metal",
            "pop": "pop",
            "reggae": "reggae",
            "rock": "rock"
        }

        search_genre = genre_map.get(genre.lower(), genre.lower())

        url = "https://api.spotify.com/v1/search"
        headers = {
            "Authorization": f"Bearer {token}"
        }

        params = {
            "q": f"genre:{search_genre}",
            "type": "track",
            "limit": limit
        }

        try:
            response = requests.get(f"{url}?{urlencode(params)}", headers=headers)
            response.raise_for_status()
            tracks = response.json().get("tracks", {}).get("items", [])

            recommendations = []
            for track in tracks:
                artists = ", ".join([artist["name"] for artist in track.get("artists", [])])
                recommendations.append({
                    "name": track["name"],
                    "artist": artists,
                    "album": track.get("album", {}).get("name", ""),
                    "image_url": track.get("album", {}).get("images", [{}])[0].get("url") if track.get("album", {}).get("images") else None,
                    "preview_url": track.get("preview_url"),
                    "external_url": track.get("external_urls", {}).get("spotify")
                })

            return recommendations
        except Exception as e:
            st.error(f"Error searching Spotify: {e}")
            return []

st.set_page_config(
    page_title="Music Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded"
)


def extract_features(y, sr):
    # MFCCs (40 coefficients)
    mfccs = np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40).T, axis=0)
    
    # Chroma STFT
    chroma = np.mean(librosa.feature.chroma_stft(y=y, sr=sr).T, axis=0)
    
    # Spectral Contrast
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=y, sr=sr).T, axis=0)
    
    # Tonnetz (tonal centroid features)
    tonnetz = np.mean(librosa.feature.tonnetz(y=librosa.effects.harmonic(y), sr=sr).T, axis=0)
    
    return np.hstack([mfccs, chroma, spectral_contrast, tonnetz])




def generate_visualizations(y, sr):
    visualizations = {}
    
    plt.figure(figsize=(10, 4), facecolor='white')
    plt.plot(np.linspace(0, len(y)/sr, len(y)), y, color='#3F51B5')  
    plt.title('Waveform', fontsize=12)
    plt.xlabel('Time (seconds)', fontsize=10)
    plt.ylabel('Amplitude', fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.7)  
    plt.tight_layout()
    
    waveform = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    plt.savefig(waveform.name, facecolor='white', edgecolor='none')
    plt.close()
    visualizations['waveform'] = waveform.name
    
    plt.figure(figsize=(10, 4))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title('Mel Spectrogram')
    plt.tight_layout()
    
    mel_spec = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    plt.savefig(mel_spec.name)
    plt.close()
    visualizations['mel_spectrogram'] = mel_spec.name
    
    plt.figure(figsize=(10, 4))
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    librosa.display.specshow(chroma, sr=sr, x_axis='time', y_axis='chroma')
    plt.colorbar()
    plt.title('Chromagram')
    plt.tight_layout()
    
    chromagram = tempfile.NamedTemporaryFile(delete=False, suffix=".png")
    plt.savefig(chromagram.name)
    plt.close()
    visualizations['chromagram'] = chromagram.name
    
    return visualizations



@st.cache_resource(show_spinner="Loading models...")
def load_models():
    models = {}
    model_dir = "models"
    
    try:
        #st.write("Loading scaler...")
        models["scaler"] = load(os.path.join(model_dir, "scaler.joblib"))
        
        #st.write("Loading label encoder...")
        models["label_encoder"] = load(
            os.path.join(model_dir, "label_encoder_ml.joblib")
        )
        
        #st.write("Loading MLP model...")
        models["mlp"] = load_model(
            os.path.join(model_dir, "tuned_mlp_model.h5")
        )
        
        #st.write("All models loaded successfully!")
        
    except Exception as e:
        st.write("Error in load_models:", str(e))
    
    return models

def get_meta_features_from_audio(features, models):
    base_preds = []

    for name in ["mlp"]:
        model = models[name]
        if name == "mlp":
            pred = model.predict(features)
            if len(pred.shape) > 2:
                pred = pred.reshape(pred.shape[0], -1)
            pred = pred[:, :10]  # assuming 10 genres
        elif hasattr(model, "predict_proba"):
            pred = model.predict_proba(features)
        else:
            pred = model.predict(features)
            pred = np.eye(10)[pred]  # one-hot encoding

        if len(pred.shape) == 1:
            pred = pred.reshape(-1, 1)
        base_preds.append(pred)

    return np.hstack(base_preds)



def get_genre_characteristics(genre):
    genre = str(genre).lower()
    characteristics = {
        "blues": {
            "description": "Blues is a melancholic genre characterized by blue notes, call-and-response patterns, and specific chord progressions.",
            "instruments": "Guitar, piano, harmonica, vocals",
            "origin": "Late 19th century, Deep South of the United States",
            "tempo": "Slow to moderate",
            "color": "#1E88E5"
        },
        "classical": {
            "description": "Classical music is characterized by complex compositions with sophisticated instrumental arrangements and formal structures.",
            "instruments": "Orchestra, piano, strings, woodwinds, brass",
            "origin": "Western culture, particularly from the 17th to 19th centuries",
            "tempo": "Varies widely, from very slow (largo) to very fast (prestissimo)",
            "color": "#FFC107"
        },
        "country": {
            "description": "Country music often features ballads and dance tunes with simple forms, folk lyrics, and harmonies often accompanied by string instruments.",
            "instruments": "Guitar, fiddle, banjo, harmonica, drums",
            "origin": "1920s, Southern United States",
            "tempo": "Moderate to fast",
            "color": "#FF9800"
        },
        "disco": {
            "description": "Disco is dance music with funky baselines, orchestral sounds, and four-on-the-floor beats.",
            "instruments": "Synthesizers, drums, electric guitar, bass guitar",
            "origin": "Early 1970s, urban nightlife scene in the United States",
            "tempo": "Fast (110-140 BPM)",
            "color": "#E91E63"
        },
        "hiphop": {
            "description": "Hip hop consists of stylized rhythmic music with rapping and often features sampling, drum machines, and turntablism.",
            "instruments": "Drum machine, turntables, samplers, synthesizers",
            "origin": "1970s, Bronx, New York City",
            "tempo": "Moderate to fast",
            "color": "#9C27B0"
        },
        "jazz": {
            "description": "Jazz is characterized by swing notes, blue notes, call and response, polyrhythms, and improvisation.",
            "instruments": "Saxophone, trumpet, piano, bass, drums",
            "origin": "Late 19th and early 20th century, New Orleans, United States",
            "tempo": "Varies widely",
            "color": "#3F51B5"
        },
        "metal": {
            "description": "Metal features highly distorted guitars, emphatic rhythms, dense bass-and-drum sound, and often virtuosic musicianship.",
            "instruments": "Electric guitar, bass guitar, drums, vocals",
            "origin": "Late 1960s and early 1970s, United Kingdom and United States",
            "tempo": "Often fast, sometimes slow and heavy",
            "color": "#212121"
        },
        "pop": {
            "description": "Pop music is characterized by accessible melodies, repetitive structure, and focus on recording, production, and technology.",
            "instruments": "Keyboards, synthesizers, drums, guitar, bass",
            "origin": "1950s, United States and United Kingdom",
            "tempo": "Moderate to fast",
            "color": "#FF4081"
        },
        "reggae": {
            "description": "Reggae features a heavy rhythmic accent on the off-beat with bass as the primary instrument.",
            "instruments": "Guitar, bass, drums, keyboard, horn section",
            "origin": "Late 1960s, Jamaica",
            "tempo": "Slow to moderate",
            "color": "#4CAF50"
        },
        "rock": {
            "description": "Rock music is centered on the electric guitar, featuring loud, distorted riffs and strong beats.",
            "instruments": "Electric guitar, bass guitar, drums, keyboards",
            "origin": "1950s, United States",
            "tempo": "Moderate to fast",
            "color": "#F44336"
        }
    }
    
    if genre.lower() not in characteristics:
        return {
            "description": "Information not available for this genre.",
            "instruments": "Various",
            "origin": "Unknown",
            "tempo": "Varies",
            "color": "#607D8B"
        }
    
    return characteristics[genre.lower()]

def header_section():
    import streamlit as st
import streamlit.components.v1 as components

st.markdown("""
    <style>
        .main-header {
            font-size: 32px;
            font-weight: bold;
            text-align: center;
            padding: 20px;
            color: var(--text_primary);
        }
        .custom-container {
            background-color: var(--bg_primary);
            padding: 20px;
            border-radius: 12px;
            color: var(--text_primary);
        }
        .custom-table {
            width: 100%;
            border-collapse: collapse;
            border-spacing: 0 10px;
        }
        .custom-table th, .custom-table td {
            padding: 12px;
            text-align: left;
        }
        .custom-table tr {
            background-color: var(--bg_secondary);
            border-radius: 8px;
        }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">🎵 Music Genre Classification 🎵</div>', unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(
    "## About",
    unsafe_allow_html=True
    )
    components.html(
    """
    <style>
        .genre-container {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            margin-top: 20px;
        }

        .genre-pill {
            background-color: #BB86FC;
            color: #ffffff;
            font-weight: 600;
            padding: 10px 20px;
            border-radius: 12px;
            box-shadow: 0 4px 10px rgba(0, 0, 0, 0.4);
            transition: all 0.3s ease;
            cursor: default;
            user-select: none;
        }

        .genre-pill:hover {
            background-color: #2a2a2a;
            transform: scale(1.05);
            box-shadow: 0 6px 14px rgba(187, 134, 252, 0.4);
        }

        .section-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #000000;
            margin-top: 40px;
            margin-bottom: 10px;
        }
    </style>

    <div class="custom-container">
        <div class="section-title">🎵 Supported Genres 🎵 </div>
        <div class="genre-container">
            <div class="genre-pill">Blues</div>
            <div class="genre-pill">Classical</div>
            <div class="genre-pill">Country</div>
            <div class="genre-pill">Disco</div>
            <div class="genre-pill">Hip Hop</div>
            <div class="genre-pill">Jazz</div>
            <div class="genre-pill">Metal</div>
            <div class="genre-pill">Pop</div>
            <div class="genre-pill">Reggae</div>
            <div class="genre-pill">Rock</div>
        </div>
    </div>
    """,
    height=200
)

with col2:
    st.markdown("## Help")
    st.info(
        """
        **Tips for best results:**
        - Use clear audio samples without background noise
        - Ensure the sample contains distinguishable musical elements
        - Longer samples (10+ seconds) provide better results
        - Try different segments of a song for more accurate classification
        
        **Settings:**
        - Sample Duration: 5-30 seconds
        - Recommended: 10-15 seconds
        """
    )

st.markdown("<hr style='border-color: var(--accent_color);'>", unsafe_allow_html=True)

def sidebar_section():
    with st.sidebar:
        st.image("https://images.unsplash.com/photo-1511671782779-c97d3d27a1d4?ixlib=rb-4.0.3&auto=format&fit=crop&w=300&q=80", use_container_width=True)
        st.markdown("## About")
        st.info(
            """
            This app uses machine learning to identify music genres from audio samples.
            
            **Supported Genres:**
            - Blues
            - Classical
            - Country
            - Disco
            - Hip Hop
            - Jazz
            - Metal
            - Pop
            - Reggae
            - Rock
            
            The model was trained on the GTZAN dataset on the following models :- SVM, Random Forest Classifier, XGBoost and Perceptron.
            """
        )
        
        st.markdown("## Settings")
        sample_duration = st.slider("Sample Duration (seconds)", 5, 30, 10, key = 'slider_1')
        confidence_threshold = st.slider("Confidence Threshold (%)", 0, 100, 20, key = 'slider_2')
        
        st.markdown("## Help")
        with st.expander("Tips for best results"):
            st.markdown(
                """
                - Use clear audio samples without background noise
                - Ensure the sample contains distinguishable musical elements
                - Longer samples (10+ seconds) provide better results
                - Try different segments of a song for more accurate classification
                """
            )

def prediction_section(models):
    st.markdown('<div class="sub-header">Upload or Record Audio</div>', unsafe_allow_html=True)
    
    tabs = st.tabs(["Upload File", "Record Microphone", "Sample Library"])
    
    if 'audio_file_path' not in st.session_state:
        st.session_state.audio_file_path = None
    
    with tabs[0]:
        uploaded_file = st.file_uploader("Choose an audio file", type=["wav", "mp3", "ogg"])
        if uploaded_file:
            temp_audio_path = tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.name.split('.')[-1]}").name
            with open(temp_audio_path, "wb") as f:
                f.write(uploaded_file.getvalue())
            
            st.audio(uploaded_file, format=f"audio/{uploaded_file.name.split('.')[-1]}")
            st.session_state.audio_file_path = temp_audio_path
            
            if st.button("🔍 Analyze Genre", key="upload_analyze"):
                return temp_audio_path
    
    with tabs[1]:
        if st.button("🎤 Start Recording (30 seconds)"):
            with st.spinner("Recording..."):
                try:
                    import sounddevice as sd
                    import wavio
                    
                    fs = 22050  
                    duration = 30  
                    recording = sd.rec(int(duration * fs), samplerate=fs, channels=1, dtype='float32')
                    
                    progress_bar = st.progress(0)
                    for i in range(100):
                        time.sleep(duration/100)
                        progress_bar.progress(i + 1)
                    
                    sd.wait()
                    
                    temp_audio_path = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
                    wavio.write(temp_audio_path, recording, fs, sampwidth=2)
                    
                    st.success("Recording complete!")
                    st.audio(temp_audio_path, format="audio/wav")
                    st.session_state.audio_file_path = temp_audio_path
                    
                    if st.button("🔍 Analyze Genre", key="record_analyze"):
                        return temp_audio_path
                    
                except Exception as e:
                    st.error(f"Error recording audio: {e}")
                    st.warning("Microphone recording may not be supported in your browser. Please try uploading a file instead.")
    
    with tabs[2]:
        st.info("Choose a sample from our library to analyze")
        sample_dir = "sample_audio"
        
        if not os.path.exists(sample_dir):
            os.makedirs(sample_dir)
            st.warning("Sample directory created. Please add some audio samples to the 'sample_audio' folder.")
        else:
            try:
                samples = [f for f in os.listdir(sample_dir) if f.endswith(('.wav', '.mp3', '.ogg'))]
                if samples:
                    samples.insert(0, 'None')
                    selected_sample = st.selectbox("Select a sample", samples)
                    
                    if selected_sample != 'None':
                        sample_path = os.path.join(sample_dir, selected_sample)
                        st.audio(sample_path)
                        st.session_state.audio_file_path = sample_path
                    else:
                        st.session_state.audio_file_path = None
                else:
                    st.warning("No audio samples found in the sample directory. Please add some audio files to the 'sample_audio' folder.")
            except Exception as e:
                st.error(f"Error accessing sample directory: {e}")
    
    return st.session_state.audio_file_path

def analyze_audio(file_path, models):
    if not file_path:
        return None

    with st.spinner("Analyzing audio..."):
        try:
            y, sr = librosa.load(file_path, duration=30)
            features = extract_features(y, sr)
            visualizations = generate_visualizations(y, sr)
            X = features.reshape(1, -1)

            if "scaler" in models:
                X = models["scaler"].transform(X)

            # Predict using MLP
            probs = models["mlp"].predict(X)[0]
            pred_idx = probs.argmax()

            # Get label encoder or fallback class list
            le = models["label_encoder"]

            # If label encoder was saved as transformed ints (e.g., y_int), reverse map it manually
            if isinstance(le, (np.ndarray, list)):
                raise ValueError("The loaded 'label_encoder' appears to be transformed values, not a LabelEncoder object. Please dump the actual encoder using `joblib.dump(le, path)`, not the transformed labels.")

            if hasattr(le, "inverse_transform"):
                genre = str(le.inverse_transform([pred_idx])[0])
                top_genres = [str(g) for g in le.inverse_transform(probs.argsort()[-3:][::-1])]
            else:
                st.error("Unsupported label encoder format. Must be LabelEncoder object.")
                return None

            top_probs = probs[probs.argsort()[-3:][::-1]] * 100

            return {
                "genre": genre,
                "confidence": probs[pred_idx] * 100,
                "top_genres": top_genres,
                "top_probs": top_probs,
                "visualizations": visualizations,
                "audio_length": len(y) / sr,
                "sample_rate": sr
            }

        except Exception as e:
            st.error(f"Error analyzing audio: {e}")
            return None


def display_results(results):
    if not results:
        return

    genre = results["genre"]
    confidence = results["confidence"]
    characteristics = get_genre_characteristics(genre)

    st.markdown(f"""
        <div class="genre-header" style="background-color: {characteristics['color']}; color: white; text-align: center; padding: 10px; border-radius: 10px;">
            <h2>{genre.upper()} ({confidence:.1f}%)</h2>
        </div>
        """, unsafe_allow_html=True)


    col1, col2 = st.columns([2, 1])

    with col1:
        viz_tabs = st.tabs(["Waveform", "Mel Spectrogram", "Chromagram"])
        with viz_tabs[0]:
            st.image(results["visualizations"]["waveform"])
        with viz_tabs[1]:
            st.image(results["visualizations"]["mel_spectrogram"])
        with viz_tabs[2]:
            st.image(results["visualizations"]["chromagram"])

    with col2:
        st.markdown(f"### {genre.title()} Characteristics")
        st.markdown(f"**Description**: {characteristics['description']}")
        st.markdown(f"**Instruments**: {characteristics['instruments']}")
        st.markdown(f"**Origin**: {characteristics['origin']}")
        st.markdown(f"**Typical Tempo**: {characteristics['tempo']}")
        st.markdown("### Audio Statistics")
        st.markdown(f"**Duration**: {results['audio_length']:.2f} seconds")
        st.markdown(f"**Sample Rate**: {results['sample_rate']} Hz")

    st.markdown("### Confidence Levels")
    fig = go.Figure(data=[go.Pie(
        labels=results["top_genres"], 
        values=results["top_probs"], 
        hole=.5,  
        textinfo='label+percent',
        hoverinfo='label+value',
        marker=dict(colors=px.colors.qualitative.Pastel)  
    )])
    fig.update_layout(
        title="Top Genre Predictions", 
        plot_bgcolor='white',  
        width=600  
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Spotify Recommendations")
    spotify_api = SpotifyAPI("36b53efa482b4e57b45a553021eb8d18", 
                         "cf72a7acb9394b29ade14b7f39d92493")
    recommended_tracks = spotify_api.search_by_genre(genre)

    if recommended_tracks:
        recommendation_cols = st.columns(len(recommended_tracks))
        for i, track in enumerate(recommended_tracks):
            with recommendation_cols[i]:
                st.markdown(f"#### [{track['name']}]({track['external_url']})")
                st.markdown(f"*{track['artist']}*")
                if track["image_url"]:
                    st.image(track["image_url"], width=300)
                if track["preview_url"]:
                    st.audio(track["preview_url"], format="audio/mp3")
    else:
        st.warning("No recommendations found for this genre.")

def main():
    apply_light_theme()
    
    header_section()
    
    models = load_models()
    
    file_path = prediction_section(models)
    
    if st.session_state.audio_file_path:
        results = analyze_audio(st.session_state.audio_file_path, models)
        
        if results:
            display_results(results)
    
    st.markdown("---")
    st.markdown(
        """
        <div style="text-align: center">
        <p> Made with ❤️ by Saumya Vani </p>
        <p>GTZAN Dataset | Ensemble Learning | Audio Processing</p>
        </div>
        """,
        unsafe_allow_html=True
    )

if __name__ == "__main__":
    main()