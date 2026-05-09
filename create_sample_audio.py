import numpy as np
import soundfile as sf
import os
import random

def create_audio_with_pattern(emotion, sample_num, duration=2, sr=22050):
    """Create realistic audio patterns for different emotions"""
    
    t = np.linspace(0, duration, int(sr * duration))
    
    if emotion == 'happy':
        # Happy: Bright, higher frequency, steady rhythm
        freq = 440 + sample_num * 10
        tone = 0.5 * np.sin(2 * np.pi * freq * t)
        # Add harmonics for brightness
        tone += 0.3 * np.sin(2 * np.pi * (freq * 2) * t)
        # Happy rhythm
        envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)
        
    elif emotion == 'sad':
        # Sad: Lower frequency, slower, descending pattern
        freq = 220 - sample_num * 5
        tone = 0.4 * np.sin(2 * np.pi * freq * t)
        # Descending pitch
        pitch_shift = np.exp(-2 * t)
        tone = tone * pitch_shift
        envelope = 0.3 + 0.2 * np.sin(2 * np.pi * 1 * t)
        
    elif emotion == 'angry':
        # Angry: Harsh, irregular, loud
        freq = 880 + sample_num * 20
        tone = 0.7 * np.sin(2 * np.pi * freq * t)
        # Add distortion
        tone += 0.4 * np.random.randn(len(t))
        # Irregular rhythm
        envelope = 0.6 + 0.4 * np.sin(2 * np.pi * 8 * t)
        
    elif emotion == 'neutral':
        # Neutral: Balanced, steady
        freq = 330
        tone = 0.3 * np.sin(2 * np.pi * freq * t)
        envelope = 0.4 + 0.1 * np.sin(2 * np.pi * 2 * t)
        
    elif emotion == 'fearful':
        # Fearful: Trembling, high pitch
        freq = 660 + sample_num * 15
        tone = 0.5 * np.sin(2 * np.pi * freq * t)
        # Add tremolo
        tremolo = 0.5 + 0.3 * np.sin(2 * np.pi * 6 * t)
        tone = tone * tremolo
        envelope = 0.4 + 0.3 * np.sin(2 * np.pi * 10 * t)
        
    else:  # surprised
        # Surprised: Sudden burst, then decay
        freq = 1046 + sample_num * 30
        tone = 0.6 * np.sin(2 * np.pi * freq * t)
        # Sudden attack
        attack = np.exp(-5 * t)
        tone = tone * (1 - attack) + 0.8 * np.sin(2 * np.pi * freq * t) * attack
        envelope = 0.7 * np.exp(-3 * t)
    
    # Apply envelope and normalize
    audio = tone * envelope
    audio = audio / np.max(np.abs(audio))
    
    return audio

def main():
    print("🎵 Creating realistic audio samples for training...")
    print("="*50)
    
    emotions = ['happy', 'sad', 'angry', 'neutral', 'fearful', 'surprised']
    
    for emotion in emotions:
        # Create folder
        os.makedirs(f'data/{emotion}', exist_ok=True)
        
        # Create 5 samples per emotion for better training
        for i in range(5):
            audio = create_audio_with_pattern(emotion, i)
            filename = f'data/{emotion}/sample_{i+1}.wav'
            sf.write(filename, audio, 22050)
            print(f"✅ Created: {filename}")
    
    print("\n" + "="*50)
    print(f"✅ Created {5*len(emotions)} audio samples")
    print("📁 Location: data/ folder")
    print("\n🎯 Now run: python train_model_final.py")

if __name__ == "__main__":
    main()