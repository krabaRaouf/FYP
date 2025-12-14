import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# 1. Load your recorded data
data = np.loadtxt('raw_ultrasound_echo.txt')
fs = 48000  # Sampling rate from your script

# 2. Parameters for the Sliding Window
# Window size: 2048 samples (approx 42ms) provides good frequency resolution
window_size = 2048
# Step size: 512 samples (approx 10ms) means 75% overlap for smooth data
step_size = 512 

# 3. Sliding Window Loop
spectrogram = []
timestamps = []

# Optional: High-pass filter to remove low-freq noise (as per Section IV.A)
b, a = butter(4, 19000 / (fs / 2), btype='high')
filtered_data = filtfilt(b, a, data)

for i in range(0, len(filtered_data) - window_size, step_size):
    # Extract the window
    window_segment = filtered_data[i : i + window_size]
    
    # Apply a Hanning window function (smooths edges to reduce spectral leakage)
    window_segment = window_segment * np.hanning(window_size)
    
    # Compute PSD (Power Spectrum Density) via FFT
    fft_spectrum = np.fft.fft(window_segment)
    power_spectrum = np.abs(fft_spectrum[:window_size // 2]) ** 2
    
    # Store result
    spectrogram.append(power_spectrum)
    timestamps.append(i / fs)

# 4. Visualization
spectrogram = np.array(spectrogram).T  # Transpose for plotting
freqs = np.fft.fftfreq(window_size, 1/fs)[:window_size // 2]

# Focus plot on the relevant range (19.8 kHz - 20.2 kHz)
mask = (freqs >= 19800) & (freqs <= 20200)

plt.figure(figsize=(12, 6))
plt.pcolormesh(timestamps, freqs[mask], 10 * np.log10(spectrogram[mask, :]), shading='auto')
plt.title('Doppler Profiling (Zoomed 19.8k - 20.2k Hz)')
plt.ylabel('Frequency (Hz)')
plt.xlabel('Time (s)')
plt.colorbar(label='Power (dB)')
plt.show()