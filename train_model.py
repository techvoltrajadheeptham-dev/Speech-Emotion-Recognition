import numpy as np
import librosa
import os
import glob
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

def extract_rich_features(file_path):
    """Extract comprehensive features for better accuracy"""
    try:
        # Load audio
        audio, sr = librosa.load(file_path, sr=22050, duration=3)
        
        # Pad if too short
        if len(audio) < sr * 3:
            audio = np.pad(audio, (0, sr*3 - len(audio)))
        
        # 1. MFCCs (20 coefficients with stats)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # 2. Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=sr)[0]
        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sr)[0]
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sr)[0]
        
        # 3. Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)[0]
        
        # 4. RMS energy
        rms = librosa.feature.rms(y=audio)[0]
        
        # 5. Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=sr)
        chroma_mean = np.mean(chroma, axis=1)
        
        # 6. Pitch features
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        pitch_mean = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
        
        # Combine all features
        features = np.concatenate([
            mfcc_mean, mfcc_std,  # 40 features
            [np.mean(spectral_centroids), np.std(spectral_centroids)],  # 2
            [np.mean(spectral_rolloff), np.std(spectral_rolloff)],  # 2
            [np.mean(spectral_bandwidth), np.std(spectral_bandwidth)],  # 2
            [np.mean(zcr), np.std(zcr)],  # 2
            [np.mean(rms), np.std(rms), np.max(rms)],  # 3
            chroma_mean[:12],  # 12
            [pitch_mean]  # 1
        ])
        
        # Handle any NaN values
        features = np.nan_to_num(features)
        
        return features
    except Exception as e:
        print(f"Error: {e}")
        return None

def load_audio_data():
    """Load all audio files from data folder"""
    print("\n🔍 Scanning for audio files...")
    
    # Find all audio files
    audio_files = []
    for ext in ['*.wav', '*.mp3', '*.m4a']:
        audio_files.extend(glob.glob(f'data/**/{ext}', recursive=True))
    
    if not audio_files:
        print("❌ No audio files found!")
        return None, None
    
    print(f"✅ Found {len(audio_files)} audio files")
    
    features_list = []
    labels_list = []
    
    for file in audio_files:
        # Extract emotion from folder name
        emotion = os.path.basename(os.path.dirname(file))
        
        # Only include our target emotions
        if emotion in ['happy', 'sad', 'angry', 'neutral', 'fearful', 'surprised']:
            features = extract_rich_features(file)
            if features is not None:
                features_list.append(features)
                labels_list.append(emotion)
                print(f"   ✓ {emotion:12s} - {os.path.basename(file)}")
    
    if len(features_list) == 0:
        print("❌ Could not extract features")
        return None, None
    
    X = np.array(features_list)
    y = np.array(labels_list)
    
    print(f"\n📊 Dataset created:")
    print(f"   Samples: {len(X)}")
    print(f"   Features: {X.shape[1]}")
    print(f"   Emotions: {np.unique(y)}")
    
    return X, y

def train_optimized_model(X, y):
    """Train optimized model for best accuracy"""
    
    # Encode labels
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train multiple models
    models = {}
    
    # Random Forest (optimized)
    print("\n🔹 Training Random Forest...")
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train_scaled, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test_scaled))
    models['Random Forest'] = (rf, rf_acc)
    print(f"   Accuracy: {rf_acc:.4f} ({rf_acc*100:.2f}%)")
    
    # Gradient Boosting (optimized)
    print("\n🔹 Training Gradient Boosting...")
    gb = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        random_state=42
    )
    gb.fit(X_train_scaled, y_train)
    gb_acc = accuracy_score(y_test, gb.predict(X_test_scaled))
    models['Gradient Boosting'] = (gb, gb_acc)
    print(f"   Accuracy: {gb_acc:.4f} ({gb_acc*100:.2f}%)")
    
    # SVM with RBF kernel
    print("\n🔹 Training SVM...")
    svm = SVC(
        kernel='rbf',
        C=100,
        gamma='scale',
        probability=True,
        random_state=42
    )
    svm.fit(X_train_scaled, y_train)
    svm_acc = accuracy_score(y_test, svm.predict(X_test_scaled))
    models['SVM'] = (svm, svm_acc)
    print(f"   Accuracy: {svm_acc:.4f} ({svm_acc*100:.2f}%)")
    
    # Select best model
    best_name = max(models, key=lambda x: models[x][1])
    best_model, best_acc = models[best_name]
    best_pred = best_model.predict(X_test_scaled)
    
    print(f"\n{'='*60}")
    print(f"🏆 BEST MODEL: {best_name}")
    print(f"🏆 ACCURACY: {best_acc:.4f} ({best_acc*100:.2f}%)")
    print(f"{'='*60}")
    
    # Cross-validation
    print("\n🔍 Cross-Validation Score:")
    cv_scores = cross_val_score(best_model, scaler.transform(X), y, cv=5)
    print(f"   Mean: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
    
    # Detailed report
    print("\n" + "="*60)
    print("📈 DETAILED CLASSIFICATION REPORT")
    print("="*60)
    print(classification_report(y_test, best_pred))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, best_pred)
    print("\n📊 CONFUSION MATRIX:")
    print(cm)
    
    # Per-class accuracy
    print("\n📊 PER-CLASS ACCURACY:")
    for i, emotion in enumerate(label_encoder.classes_):
        correct = cm[i, i]
        total = np.sum(cm[i, :])
        acc = (correct/total)*100 if total > 0 else 0
        print(f"   {emotion:12s}: {acc:.1f}% ({correct}/{total})")
    
    # Save models
    joblib.dump(best_model, 'emotion_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(label_encoder, 'label_encoder.pkl')
    
    print("\n" + "="*60)
    print("💾 MODELS SAVED:")
    print("   ✅ emotion_model.pkl")
    print("   ✅ scaler.pkl")
    print("   ✅ label_encoder.pkl")
    
    return best_acc

def main():
    print("="*60)
    print("🎙️ SPEECH EMOTION RECOGNITION - FINAL VERSION")
    print("="*60)
    
    # Load real audio data
    X, y = load_audio_data()
    
    if X is None:
        print("\n⚠️ No real audio data found!")
        print("Please run: python create_sample_audio.py first")
        return 0
    
    # Train model
    accuracy = train_optimized_model(X, y)
    
    print("\n" + "="*60)
    print(f"🎯 FINAL RESULT: {accuracy*100:.2f}% ACCURACY")
    print("="*60)
    
    print("\n🚀 NEXT STEPS:")
    print("   1. Run: streamlit run app.py")
    print("   2. Upload an audio file")
    print("   3. Get emotion prediction!")
    
    return accuracy

if __name__ == "__main__":
    accuracy = main()