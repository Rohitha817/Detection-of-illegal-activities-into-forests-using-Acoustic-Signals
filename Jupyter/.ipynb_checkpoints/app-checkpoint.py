import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import find_peaks
from scipy.fftpack import fft, dct
import pickle
import matplotlib.pyplot as plt
import streamlit as st
import seaborn as sns
from sklearn.metrics import accuracy_score
import os

# Load the trained model and feature names
with open("trained_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

# Function to add noise to the signal
def add_noise(signal, noise_level=0.01):
    """
    Add random noise to the signal.
    :param signal: Input audio signal.
    :param noise_level: Strength of the noise (default: 0.01).
    :return: Noisy signal.
    """
    noise = np.random.normal(0, noise_level, len(signal))
    return signal + noise

# Function to compute MFCCs
def compute_mfcc(signal, sr, n_mfcc=13, n_fft=2048, hop_length=512):
    pre_emphasis = 0.97
    emphasized_signal = np.append(signal[0], signal[1:] - pre_emphasis * signal[:-1])

    frame_length = int(0.025 * sr)
    frame_step = int(0.01 * sr)
    signal_length = len(emphasized_signal)
    frame_count = int(np.ceil(float(np.abs(signal_length - frame_length)) / frame_step))
    pad_signal_length = frame_count * frame_step + frame_length
    z = np.zeros((pad_signal_length - signal_length))
    pad_signal = np.append(emphasized_signal, z)

    indices = np.tile(np.arange(0, frame_length), (frame_count, 1)) + np.tile(np.arange(0, frame_count * frame_step, frame_step), (frame_length, 1)).T
    frames = pad_signal[indices.astype(np.int32, copy=False)]
    
    frames *= np.hamming(frame_length)

    NFFT = n_fft
    mag_frames = np.absolute(np.fft.rfft(frames, NFFT))
    pow_frames = ((1.0 / NFFT) * (mag_frames ** 2))

    nfilt = 40
    low_freq_mel = 0
    high_freq_mel = (2595 * np.log10(1 + (sr / 2) / 700))  
    mel_points = np.linspace(low_freq_mel, high_freq_mel, nfilt + 2)
    hz_points = (700 * (10**(mel_points / 2595) - 1))  
    bin = np.floor((NFFT + 1) * hz_points / sr)

    fbank = np.zeros((nfilt, int(np.floor(NFFT / 2 + 1))))
    for m in range(1, nfilt + 1):
        f_m_minus = int(bin[m - 1])   
        f_m = int(bin[m])             
        f_m_plus = int(bin[m + 1])    

        for k in range(f_m_minus, f_m):
            fbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
        for k in range(f_m, f_m_plus):
            fbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])

    filter_banks = np.dot(pow_frames, fbank.T)
    filter_banks = np.where(filter_banks == 0, np.finfo(float).eps, filter_banks)
    filter_banks = 20 * np.log10(filter_banks)  

    mfcc = dct(filter_banks, type=2, axis=1, norm='ortho')[:, :n_mfcc]
    return mfcc

# Feature extraction function
def extract_features(segment, sr):
    features = {}
    features['skewness'] = np.mean(((segment - np.mean(segment)) / np.std(segment))**3)
    features['std_dev'] = np.std(segment)
    features['min_peak'] = np.min(segment)
    features['max_peak'] = np.max(segment)
    features['zcr'] = np.mean(np.abs(np.diff(np.sign(segment))) / 2)
    features['peak_to_peak_amplitude'] = np.max(segment) - np.min(segment)
    features['rms_energy'] = np.sqrt(np.mean(segment**2))

    fft_vals = np.abs(fft(segment))
    fft_freqs = np.fft.fftfreq(len(segment), 1 / sr)

    spectral_centroid = np.sum(fft_freqs * fft_vals) / np.sum(fft_vals)
    features['spectral_centroid'] = spectral_centroid

    cumulative_energy = np.cumsum(fft_vals**2)
    total_energy = cumulative_energy[-1]
    rolloff_index = np.where(cumulative_energy >= 0.85 * total_energy)[0][0]
    features['spectral_rolloff'] = fft_freqs[rolloff_index]

    spectral_bandwidth = np.sqrt(np.sum(((fft_freqs - spectral_centroid)**2) * fft_vals) / np.sum(fft_vals))
    features['spectral_bandwidth'] = spectral_bandwidth

    spectral_energy = np.sum(fft_vals**2)
    features['spectral_energy'] = spectral_energy

    mfccs = compute_mfcc(segment, sr, n_mfcc=13)
    features['mfcc'] = mfccs.mean(axis=0).tolist()  

    return features

# Function to predict audio classification
def predict_audio(audio_path, model, add_noise_flag=False, noise_level=0.01):
    sample_rate, signal = wavfile.read(audio_path)

    if len(signal.shape) > 1:
        signal = signal.mean(axis=1)

    signal = signal / np.max(np.abs(signal))  # Normalize

    # Add noise if flag is True
    if add_noise_flag:
        signal = add_noise(signal, noise_level=noise_level)

    segments = []
    peaks, _ = find_peaks(signal, height=0.3, distance=sample_rate // 4)
    for peak in peaks:
        start = max(0, int(peak - 0.2 * sample_rate))
        end = min(len(signal), int(peak + 0.2 * sample_rate))
        segments.append(signal[start:end])

    all_features = [extract_features(segment, sample_rate) for segment in segments]
    df_input = pd.DataFrame(all_features)

    if "mfcc" in df_input.columns:
        mfcc_features = pd.DataFrame(df_input["mfcc"].tolist()).iloc[:, :13]
        mfcc_features.columns = [f"mfcc_{i+1}" for i in range(mfcc_features.shape[1])]
        df_input = pd.concat([df_input.drop(columns=["mfcc"]), mfcc_features], axis=1)

    df_input = df_input.fillna(0)

    # Ensure columns match training
    df_input = df_input.reindex(columns=feature_names, fill_value=0)  # Match training features

    prediction = model.predict(df_input)
    return "TrueData" if prediction[0] == 1 else "FalseData", signal, sample_rate, mfcc_features, df_input

# Function to evaluate the model and compute accuracy
def evaluate_accuracy(test_data_path, model, add_noise_flag=False, noise_level=0.01):
    true_labels = []
    predicted_labels = []

    # Iterate through the test dataset
    for label in ["TrueData", "FalseData"]:
        label_folder = os.path.join(test_data_path, label)
        for file in os.listdir(label_folder):
            if file.endswith(".wav"):
                audio_path = os.path.join(label_folder, file)
                
                # Predict the label
                prediction, _, _, _, _ = predict_audio(audio_path, model, add_noise_flag=add_noise_flag, noise_level=noise_level)
                predicted_labels.append(prediction)
                true_labels.append(label)

    # Calculate accuracy
    accuracy = accuracy_score(true_labels, predicted_labels)
    return accuracy

# Streamlit App
st.title("Audio Classification App")
st.write("Upload a .wav file to classify it as TrueData or FalseData.")

# File upload widget
uploaded_file = st.file_uploader("Choose a .wav file", type="wav")

if uploaded_file is not None:
    # Save the uploaded file
    audio_path = "uploaded_audio.wav"
    with open(audio_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    # Predict the audio
    result, signal, sample_rate, mfcc_features, df_input = predict_audio(audio_path, model)
    st.write(f"*Prediction:* {result}")

    # Buttons for visualizations
    if st.button("Show Waveform"):
        st.write("### Waveform")
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(signal)
        ax.set_title("Waveform")
        ax.set_xlabel("Time")
        ax.set_ylabel("Amplitude")
        st.pyplot(fig)

    if st.button("Show Spectrogram"):
        st.write("### Spectrogram")
        fig, ax = plt.subplots(figsize=(10, 4))
        Pxx, freqs, bins, im = ax.specgram(signal, Fs=sample_rate, cmap='viridis')
        fig.colorbar(im, ax=ax, label="Intensity (dB)")
        ax.set_title("Spectrogram")
        ax.set_xlabel("Time")
        ax.set_ylabel("Frequency")
        st.pyplot(fig)

    if st.button("Show MFCC Heatmap"):
        st.write("### MFCC Heatmap")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.heatmap(mfcc_features.T, ax=ax, cmap='viridis', annot=False)
        ax.set_title("MFCC Heatmap")
        ax.set_xlabel("Time")
        ax.set_ylabel("MFCC Coefficients")
        st.pyplot(fig)

    # Correlation Heatmap
    if st.button("Show Correlation Heatmap"):
        st.write("### Correlation Heatmap")
        corr = df_input.corr()
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        ax.set_title("Feature Correlation Heatmap")
        st.pyplot(fig)

# Evaluate the model and display accuracy
# Evaluate the model and display accuracy
if st.button("Evaluate Model Accuracy"):
    test_data_path = "C:/Users/veera/OneDrive/Desktop/Test"  # Replace with the path to your test dataset
    
    # Fixed noise level (hidden from the user)
    noise_level = 0.01  # You can adjust this value as needed
    
    # Apply noise to the test data
    add_noise_flag = True  # Always add noise (hidden from the user)
    accuracy = evaluate_accuracy(test_data_path, model, add_noise_flag=add_noise_flag, noise_level=noise_level)
    st.write(f"*Model Accuracy:* {accuracy:.2f}")