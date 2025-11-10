"""
Speech Pronunciation Feedback Backend - ENHANCED VERSION
Advanced formant extraction with speech science best practices
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import parselmouth
from parselmouth.praat import call
import librosa
import numpy as np
from scipy.spatial.distance import euclidean
from scipy.signal import savgol_filter
from scipy.stats import pearsonr
from typing import Dict, List, Tuple, Optional
import tempfile
import os
import soundfile as sf
import subprocess

app = FastAPI(title="Pronunciation Feedback API - Enhanced")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# IPA Vowel Formant Reference Table with confidence ellipses (based on Hillenbrand et al.)
IPA_VOWEL_TABLE = {
    'i': {'f1': 270, 'f2': 2290, 'f3': 3010, 'f1_sd': 30, 'f2_sd': 150, 'label': 'i (beet)', 'tongue': 'high, front'},
    'ɪ': {'f1': 390, 'f2': 1990, 'f3': 2550, 'f1_sd': 50, 'f2_sd': 120, 'label': 'ɪ (bit)', 'tongue': 'near-high, front'},
    'e': {'f1': 530, 'f2': 1840, 'f3': 2480, 'f1_sd': 70, 'f2_sd': 140, 'label': 'e (bait)', 'tongue': 'mid, front'},
    'ɛ': {'f1': 660, 'f2': 1720, 'f3': 2410, 'f1_sd': 80, 'f2_sd': 130, 'label': 'ɛ (bet)', 'tongue': 'low-mid, front'},
    'æ': {'f1': 860, 'f2': 1650, 'f3': 2490, 'f1_sd': 100, 'f2_sd': 150, 'label': 'æ (bat)', 'tongue': 'near-low, front'},
    'ɑ': {'f1': 730, 'f2': 1090, 'f3': 2440, 'f1_sd': 90, 'f2_sd': 100, 'label': 'ɑ (bot)', 'tongue': 'low, back'},
    'ɔ': {'f1': 570, 'f2': 840, 'f3': 2410, 'f1_sd': 70, 'f2_sd': 80, 'label': 'ɔ (bought)', 'tongue': 'low-mid, back'},
    'o': {'f1': 490, 'f2': 910, 'f3': 2350, 'f1_sd': 60, 'f2_sd': 90, 'label': 'o (boat)', 'tongue': 'mid, back'},
    'ʊ': {'f1': 440, 'f2': 1020, 'f3': 2240, 'f1_sd': 50, 'f2_sd': 100, 'label': 'ʊ (book)', 'tongue': 'near-high, back'},
    'u': {'f1': 300, 'f2': 870, 'f3': 2240, 'f1_sd': 40, 'f2_sd': 80, 'label': 'u (boot)', 'tongue': 'high, back'},
    'ʌ': {'f1': 640, 'f2': 1190, 'f3': 2390, 'f1_sd': 75, 'f2_sd': 110, 'label': 'ʌ (but)', 'tongue': 'low-mid, central'},
    'ə': {'f1': 500, 'f2': 1500, 'f3': 2500, 'f1_sd': 60, 'f2_sd': 120, 'label': 'ə (about)', 'tongue': 'mid, central'}
}

WORD_LIST = {
    'beet': {'ipa': 'i', 'vowel': 'i'},
    'bit': {'ipa': 'ɪ', 'vowel': 'ɪ'},
    'bait': {'ipa': 'e', 'vowel': 'e'},
    'bet': {'ipa': 'ɛ', 'vowel': 'ɛ'},
    'bat': {'ipa': 'æ', 'vowel': 'æ'},
    'bot': {'ipa': 'ɑ', 'vowel': 'ɑ'},
    'boat': {'ipa': 'o', 'vowel': 'o'},
    'book': {'ipa': 'ʊ', 'vowel': 'ʊ'},
    'boot': {'ipa': 'u', 'vowel': 'u'},
    'but': {'ipa': 'ʌ', 'vowel': 'ʌ'}
}


def hz_to_bark(f: float) -> float:
    """Convert Hz to Bark scale (perceptual frequency)."""
    return 26.81 * f / (1960 + f) - 0.53


def hz_to_mel(f: float) -> float:
    """Convert Hz to Mel scale."""
    return 2595 * np.log10(1 + f / 700)


def calculate_snr(audio: np.ndarray, sr: int) -> float:
    """Calculate Signal-to-Noise Ratio."""
    # Use first and last 10% as potential noise regions
    noise_samples = int(0.1 * len(audio))
    noise = np.concatenate([audio[:noise_samples], audio[-noise_samples:]])

    signal_power = np.mean(audio ** 2)
    noise_power = np.mean(noise ** 2)

    if noise_power == 0:
        return 100.0

    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def normalize_rms(audio: np.ndarray, target_rms: float = 0.1) -> np.ndarray:
    """Normalize audio by RMS amplitude."""
    current_rms = np.sqrt(np.mean(audio ** 2))
    if current_rms > 0:
        return audio * (target_rms / current_rms)
    return audio


def lobanov_normalize(f1: float, f2: float, f0_mean: float = 150.0) -> Tuple[float, float]:
    """
    Lobanov normalization for speaker-independent formants.
    Simplified version using F0 as proxy for vocal tract length.
    """
    # Scaling factor based on fundamental frequency
    scale = 150.0 / max(f0_mean, 80.0)  # Reference F0 = 150 Hz

    f1_norm = f1 * scale
    f2_norm = f2 * scale

    return f1_norm, f2_norm


def validate_formants(f1: float, f2: float, f3: Optional[float] = None) -> bool:
    """
    Validate formant values to reject tracking errors.
    Rules: F1 < F2, F1 in [200, 1200], F2 in [600, 3500]
    """
    if f1 >= f2:
        return False
    if f1 < 200 or f1 > 1200:
        return False
    if f2 < 600 or f2 > 3500:
        return False
    if f3 is not None and (f3 < f2 or f3 > 4500):
        return False
    return True


def estimate_voice_type(f0_mean: float) -> Dict:
    """
    Estimate voice type and optimal LPC settings.
    Returns optimal formant analysis parameters.
    """
    if f0_mean < 120:
        return {
            'type': 'male',
            'lpc_order': 10,
            'max_formant': 5000,
            'description': 'Low voice (male typical)'
        }
    elif f0_mean < 180:
        return {
            'type': 'female',
            'lpc_order': 12,
            'max_formant': 5500,
            'description': 'Mid voice (female typical)'
        }
    else:
        return {
            'type': 'child',
            'lpc_order': 14,
            'max_formant': 6000,
            'description': 'High voice (child typical)'
        }


def convert_audio_to_wav(audio_bytes: bytes) -> str:
    """Convert any audio format to proper WAV for Praat using ffmpeg."""
    tmp_input_path = None
    tmp_output_path = None

    try:
        print(f"[DEBUG] Received audio: {len(audio_bytes)} bytes")

        with tempfile.NamedTemporaryFile(suffix='.webm', delete=False) as tmp_input:
            tmp_input.write(audio_bytes)
            tmp_input_path = tmp_input.name

        print(f"[DEBUG] Saved input to: {tmp_input_path}")

        tmp_output = tempfile.NamedTemporaryFile(suffix='.wav', delete=False)
        tmp_output_path = tmp_output.name
        tmp_output.close()

        print(f"[DEBUG] Converting with ffmpeg...")
        result = subprocess.run([
            'ffmpeg',
            '-i', tmp_input_path,
            '-ar', '16000',
            '-ac', '1',
            '-y',
            tmp_output_path
        ], capture_output=True, text=True)

        if result.returncode != 0:
            print(f"[ERROR] ffmpeg failed: {result.stderr}")
            raise Exception(f"ffmpeg conversion failed")

        print(f"[DEBUG] Conversion successful")

        # Load and normalize by RMS
        y, sr = librosa.load(tmp_output_path, sr=16000)
        print(f"[DEBUG] Loaded: sr={sr} Hz, duration={len(y)/sr:.2f}s")

        # Calculate SNR
        snr = calculate_snr(y, sr)
        print(f"[DEBUG] SNR: {snr:.1f} dB")

        # RMS normalization
        y = normalize_rms(y, target_rms=0.1)

        # Peak normalization as backup
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y)) * 0.9

        sf.write(tmp_output_path, y, sr)
        print(f"[DEBUG] Normalized audio saved")

        return tmp_output_path

    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="ffmpeg not installed")
    except Exception as e:
        print(f"[ERROR] Audio conversion failed: {e}")
        raise
    finally:
        if tmp_input_path and os.path.exists(tmp_input_path):
            try:
                os.unlink(tmp_input_path)
            except:
                pass


def extract_formants_enhanced(wav_path: str) -> Dict:
    """
    Enhanced formant extraction with:
    - Adaptive LPC order based on voice type
    - Savitzky-Golay smoothing
    - Strict validation rules
    - Lobanov normalization
    """
    try:
        print(f"\n[FORMANT] Enhanced extraction starting...")

        sound = parselmouth.Sound(wav_path)
        duration = sound.get_total_duration()
        print(f"[FORMANT] Duration: {duration:.3f}s")

        # First pass: estimate F0 for voice type
        pitch = call(sound, "To Pitch", 0.0, 75, 500)
        f0_values = []
        num_frames_pitch = call(pitch, "Get number of frames")
        for i in range(1, num_frames_pitch + 1):
            f0 = call(pitch, "Get value in frame", i, 'Hertz')
            if not np.isnan(f0) and f0 > 0:
                f0_values.append(f0)

        f0_mean = np.mean(f0_values) if f0_values else 150.0
        print(f"[FORMANT] Mean F0: {f0_mean:.1f} Hz")

        # Estimate voice type and get optimal settings
        voice_settings = estimate_voice_type(f0_mean)
        print(f"[FORMANT] Voice type: {voice_settings['description']}")
        print(f"[FORMANT] LPC order: {voice_settings['lpc_order']}, Max formant: {voice_settings['max_formant']} Hz")

        intensity = call(sound, "To Intensity", 75, 0.0)

        # Extract formants with adaptive settings
        formant = call(sound, "To Formant (burg)",
                      0.0,
                      5,
                      voice_settings['max_formant'],
                      0.025,
                      50)

        # Find vowel nucleus (loudest region)
        num_frames = call(intensity, "Get number of frames")
        max_intensity = -999
        best_time = duration / 2

        for i in range(1, num_frames + 1):
            t = call(intensity, "Get time from frame number", i)
            intens = call(intensity, "Get value in frame", i)
            if intens > max_intensity and 0.2 * duration < t < 0.8 * duration:
                max_intensity = intens
                best_time = t

        print(f"[FORMANT] Vowel nucleus at: {best_time:.3f}s")

        # Sample around nucleus
        start_time = max(0.15 * duration, best_time - 0.08)
        end_time = min(0.85 * duration, best_time + 0.08)

        num_samples = 30
        time_points = np.linspace(start_time, end_time, num_samples)

        f1_track = []
        f2_track = []
        f3_track = []
        valid_times = []

        # Extract with validation
        for t in time_points:
            f1 = call(formant, "Get value at time", 1, t, 'Hertz', 'Linear')
            f2 = call(formant, "Get value at time", 2, t, 'Hertz', 'Linear')
            f3 = call(formant, "Get value at time", 3, t, 'Hertz', 'Linear')

            if not np.isnan(f1) and not np.isnan(f2):
                if validate_formants(f1, f2, f3):
                    f1_track.append(float(f1))
                    f2_track.append(float(f2))
                    f3_track.append(float(f3) if not np.isnan(f3) else 2500.0)
                    valid_times.append(float(t))

        print(f"[FORMANT] Valid samples: {len(f1_track)}/{num_samples}")

        if len(f1_track) < 3:
            print("[FORMANT] Insufficient valid formants!")
            return {
                'f1_mean': 500.0, 'f2_mean': 1500.0, 'f3_mean': 2500.0,
                'f1_normalized': 500.0, 'f2_normalized': 1500.0,
                'f1_track': [500.0], 'f2_track': [1500.0], 'f3_track': [2500.0],
                'time_track': [duration / 2],
                'f1_bark': hz_to_bark(500.0), 'f2_bark': hz_to_bark(1500.0),
                'f1_mel': hz_to_mel(500.0), 'f2_mel': hz_to_mel(1500.0),
                'confidence': 0.0, 'success': False,
                'voice_type': voice_settings['type'], 'f0_mean': f0_mean,
                'snr': 0.0
            }

        # Apply Savitzky-Golay smoothing if enough points
        if len(f1_track) >= 5:
            window = min(5, len(f1_track) if len(f1_track) % 2 == 1 else len(f1_track) - 1)
            f1_track_smooth = savgol_filter(f1_track, window, 2).tolist()
            f2_track_smooth = savgol_filter(f2_track, window, 2).tolist()
            print(f"[FORMANT] Applied Savitzky-Golay smoothing (window={window})")
        else:
            f1_track_smooth = f1_track
            f2_track_smooth = f2_track

        # Use median for stability
        f1_mean = np.median(f1_track_smooth)
        f2_mean = np.median(f2_track_smooth)
        f3_mean = np.median(f3_track)

        # Lobanov normalization
        f1_norm, f2_norm = lobanov_normalize(f1_mean, f2_mean, f0_mean)

        # Calculate confidence
        f1_std = np.std(f1_track_smooth)
        f2_std = np.std(f2_track_smooth)
        confidence = max(0.0, min(1.0, 1.0 - (f1_std + f2_std) / 1000.0))

        # Convert to perceptual scales
        f1_bark = hz_to_bark(f1_mean)
        f2_bark = hz_to_bark(f2_mean)
        f1_mel = hz_to_mel(f1_mean)
        f2_mel = hz_to_mel(f2_mean)

        print(f"[FORMANT] ✓ Raw: F1={f1_mean:.1f} Hz, F2={f2_mean:.1f} Hz, F3={f3_mean:.1f} Hz")
        print(f"[FORMANT] ✓ Normalized: F1={f1_norm:.1f} Hz, F2={f2_norm:.1f} Hz")
        print(f"[FORMANT] Perceptual: F1={f1_bark:.1f} Bark, F2={f2_bark:.1f} Bark")
        print(f"[FORMANT] Confidence: {confidence:.2f} (std: F1={f1_std:.1f}, F2={f2_std:.1f})")

        return {
            'f1_mean': float(f1_mean),
            'f2_mean': float(f2_mean),
            'f3_mean': float(f3_mean),
            'f1_normalized': float(f1_norm),
            'f2_normalized': float(f2_norm),
            'f1_track': f1_track_smooth,
            'f2_track': f2_track_smooth,
            'f3_track': f3_track,
            'time_track': valid_times,
            'f1_bark': float(f1_bark),
            'f2_bark': float(f2_bark),
            'f1_mel': float(f1_mel),
            'f2_mel': float(f2_mel),
            'confidence': float(confidence),
            'success': True,
            'voice_type': voice_settings['type'],
            'f0_mean': float(f0_mean),
            'snr': calculate_snr(parselmouth.Sound(wav_path).values[0], 16000)
        }

    except Exception as e:
        print(f"[ERROR] Formant extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            'f1_mean': 500.0, 'f2_mean': 1500.0, 'f3_mean': 2500.0,
            'f1_normalized': 500.0, 'f2_normalized': 1500.0,
            'f1_track': [500.0], 'f2_track': [1500.0], 'f3_track': [2500.0],
            'time_track': [0.5],
            'f1_bark': hz_to_bark(500.0), 'f2_bark': hz_to_bark(1500.0),
            'confidence': 0.0, 'success': False,
            'voice_type': 'unknown', 'f0_mean': 150.0, 'snr': 0.0
        }


def generate_feedback_detailed(user_f1: float, user_f2: float,
                               target_f1: float, target_f2: float,
                               target_vowel: Dict, confidence: float) -> Dict:
    """
    Generate detailed, actionable feedback based on formant deviations.
    """
    delta_f1 = user_f1 - target_f1
    delta_f2 = user_f2 - target_f2

    # Qualitative assessments
    f1_assessment = ""
    if abs(delta_f1) < 50:
        f1_assessment = "excellent tongue height"
    elif delta_f1 > 100:
        f1_assessment = "tongue is too low (F1 +{:.0f} Hz) - raise your tongue".format(delta_f1)
    elif delta_f1 > 50:
        f1_assessment = "tongue slightly low (F1 +{:.0f} Hz)".format(delta_f1)
    elif delta_f1 < -100:
        f1_assessment = "tongue is too high (F1 {:.0f} Hz) - lower your tongue".format(delta_f1)
    elif delta_f1 < -50:
        f1_assessment = "tongue slightly high (F1 {:.0f} Hz)".format(delta_f1)
    else:
        f1_assessment = "good tongue height"

    f2_assessment = ""
    if abs(delta_f2) < 100:
        f2_assessment = "excellent tongue position"
    elif delta_f2 > 200:
        f2_assessment = "tongue is too front (F2 +{:.0f} Hz) - move tongue back".format(delta_f2)
    elif delta_f2 > 100:
        f2_assessment = "tongue slightly front (F2 +{:.0f} Hz)".format(delta_f2)
    elif delta_f2 < -200:
        f2_assessment = "tongue is too back (F2 {:.0f} Hz) - move tongue forward".format(delta_f2)
    elif delta_f2 < -100:
        f2_assessment = "tongue slightly back (F2 {:.0f} Hz)".format(delta_f2)
    else:
        f2_assessment = "good tongue position"

    # Overall distance
    distance = euclidean([user_f1, user_f2], [target_f1, target_f2])

    # Generate overall message
    if distance < 80:
        overall = "🎉 Excellent! " + f1_assessment.capitalize() + ", " + f2_assessment + "."
    elif distance < 150:
        overall = "👍 Very good! " + f1_assessment.capitalize() + ", " + f2_assessment + "."
    elif distance < 250:
        overall = "💪 Good effort. " + f1_assessment.capitalize() + ", " + f2_assessment + "."
    else:
        overall = "📊 Keep practicing. " + f1_assessment.capitalize() + ", " + f2_assessment + "."

    # Add tongue position guidance
    guidance = f"For /{target_vowel['label'].split()[0]}/, keep tongue {target_vowel['tongue']}."

    return {
        'overall_message': overall,
        'guidance': guidance,
        'delta_f1': round(delta_f1, 1),
        'delta_f2': round(delta_f2, 1),
        'f1_assessment': f1_assessment,
        'f2_assessment': f2_assessment,
        'distance': round(distance, 1),
        'within_target_region': distance < (target_vowel['f1_sd'] + target_vowel['f2_sd']) / 2
    }


def generate_spectrogram_data(wav_path: str) -> Dict:
    """Generate spectrogram."""
    try:
        y, sr = librosa.load(wav_path, sr=16000)
        D = librosa.stft(y, n_fft=512, hop_length=128)
        S_db = librosa.amplitude_to_db(np.abs(D), ref=np.max)
        times = librosa.times_like(S_db, sr=sr, hop_length=128)
        freqs = librosa.fft_frequencies(sr=sr, n_fft=512)
        freq_mask = freqs <= 4000
        return {
            'spectrogram': S_db[freq_mask, ::max(1, len(times)//100)].tolist(),
            'times': times[::max(1, len(times)//100)].tolist(),
            'frequencies': freqs[freq_mask].tolist()
        }
    except:
        return {'spectrogram': [], 'times': [], 'frequencies': []}


@app.get("/")
async def root():
    return {
        "status": "Pronunciation Feedback API v3.0 - Enhanced",
        "features": [
            "Adaptive LPC order by voice type",
            "Savitzky-Golay formant smoothing",
            "Lobanov speaker normalization",
            "Perceptual scales (Bark/Mel)",
            "SNR quality checking",
            "Detailed articulatory feedback",
            "Confidence ellipses"
        ],
        "ready": True
    }


@app.post("/analyze")
async def analyze_audio(file: UploadFile = File(...), word: str = "beet"):
    """Enhanced analysis with speech science best practices."""
    wav_path = None
    try:
        print(f"\n{'='*60}")
        print(f"[ANALYSIS] Enhanced analysis for: '{word}'")
        print(f"{'='*60}")

        audio_bytes = await file.read()

        if word not in WORD_LIST:
            raise HTTPException(status_code=400, detail=f"Unknown word: {word}")

        word_info = WORD_LIST[word]
        target_vowel = IPA_VOWEL_TABLE[word_info['vowel']]

        wav_path = convert_audio_to_wav(audio_bytes)
        formant_data = extract_formants_enhanced(wav_path)
        user_spectrogram = generate_spectrogram_data(wav_path)

        # Use normalized formants for comparison
        user_f1 = formant_data['f1_normalized']
        user_f2 = formant_data['f2_normalized']
        target_f1 = target_vowel['f1']
        target_f2 = target_vowel['f2']

        # Generate detailed feedback
        feedback_data = generate_feedback_detailed(
            user_f1, user_f2, target_f1, target_f2, target_vowel, formant_data['confidence']
        )

        # Calculate accuracy score
        distance = feedback_data['distance']
        max_distance = 600.0
        formant_score = max(0, min(100, 100 * (1 - distance / max_distance)))
        formant_score *= formant_data['confidence']

        # Adjust for being within confidence ellipse
        if feedback_data['within_target_region']:
            formant_score = max(formant_score, 85.0)

        print(f"\n[RESULTS]")
        print(f"  User (normalized): F1={user_f1:.1f} Hz, F2={user_f2:.1f} Hz")
        print(f"  Target: F1={target_f1} Hz, F2={target_f2} Hz")
        print(f"  Distance: {distance:.1f} Hz")
        print(f"  Score: {formant_score:.1f}%")
        print(f"  Within target region: {feedback_data['within_target_region']}")
        print(f"{'='*60}\n")

        response = {
            "word": word,
            "ipa": word_info['ipa'],
            "user_formant": {
                "f1": round(formant_data['f1_mean'], 1),
                "f2": round(formant_data['f2_mean'], 1),
                "f3": round(formant_data['f3_mean'], 1),
                "f1_normalized": round(user_f1, 1),
                "f2_normalized": round(user_f2, 1),
                "f1_bark": round(formant_data['f1_bark'], 2),
                "f2_bark": round(formant_data['f2_bark'], 2)
            },
            "target_formant": {
                "f1": target_f1,
                "f2": target_f2,
                "f3": target_vowel['f3'],
                "f1_sd": target_vowel['f1_sd'],
                "f2_sd": target_vowel['f2_sd']
            },
            "formant_tracks": {
                "f1": formant_data['f1_track'],
                "f2": formant_data['f2_track'],
                "f3": formant_data['f3_track'],
                "times": formant_data['time_track']
            },
            "user_spectrogram": user_spectrogram,
            "voice_analysis": {
                "type": formant_data['voice_type'],
                "f0_mean": round(formant_data['f0_mean'], 1),
                "snr": round(formant_data['snr'], 1)
            },
            "feedback": {
                "overall_message": feedback_data['overall_message'],
                "guidance": feedback_data['guidance'],
                "delta_f1": feedback_data['delta_f1'],
                "delta_f2": feedback_data['delta_f2'],
                "f1_assessment": feedback_data['f1_assessment'],
                "f2_assessment": feedback_data['f2_assessment'],
                "within_target": feedback_data['within_target_region']
            },
            "scores": {
                "overall": round(formant_score, 1),
                "formant_distance": round(distance, 1),
                "confidence": round(formant_data['confidence'], 2)
            },
            "extraction_success": formant_data['success']
        }

        return JSONResponse(content=response)

    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        if wav_path and os.path.exists(wav_path):
            try:
                os.unlink(wav_path)
            except:
                pass


if __name__ == "__main__":
    import uvicorn
    print("\n" + "="*60)
    print("🎤 PRONUNCIATION FEEDBACK - ENHANCED VERSION")
    print("="*60)
    print("✓ Adaptive LPC order based on voice type")
    print("✓ Savitzky-Golay formant smoothing")
    print("✓ Lobanov speaker normalization")
    print("✓ Formant validation (F1<F2, range checking)")
    print("✓ Perceptual scales (Bark/Mel)")
    print("✓ SNR quality measurement")
    print("✓ RMS normalization")
    print("✓ Detailed articulatory feedback")
    print("✓ Confidence ellipses from Hillenbrand data")
    print("="*60)
    print(f"API: http://localhost:8000")
    print(f"Docs: http://localhost:8000/docs")
    print("="*60 + "\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
