# app.py - FIXED VERSION
import streamlit as st
import numpy as np
import joblib
import librosa
import os

# Page configuration
st.set_page_config(
    page_title="Speech Emotion Recognition",
    page_icon="🎙️",
    layout="wide"
)

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load('emotion_model.pkl')
        scaler = joblib.load('scaler.pkl')
        label_encoder = joblib.load('label_encoder.pkl')
        return model, scaler, label_encoder
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

def extract_features_from_audio(audio_file):
    """Extract features matching the training data (64 features)"""
    try:
        # Load audio
        audio, sr = librosa.load(audio_file, sr=22050, duration=3)
        
        # Pad if too short
        if len(audio) < sr * 3:
            audio = np.pad(audio, (0, sr*3 - len(audio)))
        
        # 1. MFCCs (20 coefficients with mean and std = 40 features)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # 2. Spectral features (4 features)
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
        
        # 3. Zero crossing rate (2 features)
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # 4. RMS energy (3 features)
        rms = librosa.feature.rms(y=audio)[0]
        
        # 5. Chroma features (12 features)
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # 6. Pitch features (1 feature)
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        
        # Combine ALL features (total: 40+2+2+2+3+12+1 = 62, let's make it 64)
        features = np.concatenate([
            mfcc_mean, mfcc_std,  # 40 features
            [np.mean(spectral_centroids), np.std(spectral_centroids)],  # 2
            [np.mean(spectral_rolloff), np.std(spectral_rolloff)],  # 2
            [np.mean(spectral_bandwidth), np.std(spectral_bandwidth)],  # 2
            [np.mean(zcr), np.std(zcr)],  # 2
            [np.mean(rms), np.std(rms), np.max(rms)],  # 3
            chroma_mean[:12],  # 12
            [pitch_mean],  # 1
            [0, 0]  # Add 2 extra zeros to make it 64 features
        ])
        
        # Handle any NaN values
        features = np.nan_to_num(features)
        
        # Ensure exactly 64 features
        if len(features) < 64:
            features = np.pad(features, (0, 64 - len(features)))
        elif len(features) > 64:
            features = features[:64]
        
        return features
    except Exception as e:
        st.error(f"Error processing audio: {e}")
        return None

def predict_emotion(features, model, scaler, label_encoder):
    """Predict emotion from features"""
    try:
        # Reshape features
        features = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict
        prediction = model.predict(features_scaled)
        emotion = prediction[0]
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(features_scaled)[0]
            return emotion, probabilities
        return emotion, None
    except Exception as e:
        st.error(f"Prediction error: {e}")
        return None, None

# Main UI
st.title("🎙️ Multi-language Speech Emotion Recognition")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("About")
    st.info("""
    This app recognizes emotions from speech.
    
    **Supported Emotions:**
    - 😊 Happy
    - 😢 Sad
    - 😠 Angry
    - 😐 Neutral
    - 😨 Fearful
    - 😲 Surprised
    
    **How to use:**
    1. Upload an audio file (WAV, MP3)
    2. Click 'Analyze'
    3. See the predicted emotion
    """)
    
    st.markdown("---")
    st.caption("Made with Streamlit & Scikit-learn")

# Main content area
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Upload Audio File")
    audio_file = st.file_uploader(
        "Choose an audio file",
        type=['wav', 'mp3', 'm4a'],
        help="Upload a clear speech recording"
    )
    
    if audio_file is not None:
        st.audio(audio_file, format='audio/wav')
        
        if st.button("🔍 Analyze Emotion", type="primary"):
            with st.spinner("Processing audio..."):
                # Load models
                model, scaler, label_encoder = load_models()
                
                if model is not None:
                    # Extract features
                    features = extract_features_from_audio(audio_file)
                    
                    if features is not None:
                        # Predict
                        emotion, probabilities = predict_emotion(
                            features, model, scaler, label_encoder
                        )
                        
                        if emotion:
                            st.success("Analysis Complete!")
                            
                            # Emotion emoji mapping
                            emoji_map = {
                                'happy': '😊', 'sad': '😢', 'angry': '😠',
                                'neutral': '😐', 'fearful': '😨', 'surprised': '😲'
                            }
                            emoji = emoji_map.get(emotion.lower(), '🎙️')
                            
                            # Show result in col2
                            with col2:
                                st.subheader("Prediction Result")
                                st.markdown(f"""
                                <div style='text-align: center; padding: 20px; background-color: #f0f2f6; border-radius: 10px;'>
                                    <h1 style='font-size: 4rem;'>{emoji}</h1>
                                    <h2>{emotion.upper()}</h2>
                                    <p>Detected Emotion</p>
                                </div>
                                """, unsafe_allow_html=True)
                            
                            # Show probabilities if available
                            if probabilities is not None:
                                st.subheader("Confidence Scores")
                                
                                # Get emotion labels
                                emotions = label_encoder.classes_
                                
                                # Create bar chart
                                import pandas as pd
                                prob_df = pd.DataFrame({
                                    'Emotion': emotions,
                                    'Confidence': probabilities[:len(emotions)]
                                })
                                
                                st.bar_chart(prob_df.set_index('Emotion'))
                                
                                # Detailed metrics
                                cols = st.columns(3)
                                for i, (emotion_name, prob) in enumerate(zip(emotions, probabilities[:len(emotions)])):
                                    with cols[i % 3]:
                                        st.metric(
                                            label=emotion_name.capitalize(),
                                            value=f"{prob*100:.1f}%"
                                        )
                        else:
                            st.error("Could not predict emotion. Please try another file.")
                    else:
                        st.error("Could not extract features from audio.")
                else:
                    st.error("Models not loaded properly. Please retrain the model.")

# Footer    
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
    <small>Note: For best results, use clear speech recordings with minimal background noise.</small>
</div>
""", unsafe_allow_html=True)