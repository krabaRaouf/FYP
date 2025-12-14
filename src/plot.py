import numpy as np
import matplotlib.pyplot as plt
from filters import filtered_data

# Load the signal
data = filtered_data

# Sampling frequency (CHANGE THIS)
Fs = 48000   # example: 48 kHz

# Number of samples
N = len(data)

# Compute FFT
fft_vals = np.fft.fft(data)
fft_freqs = np.fft.fftfreq(N, 1/Fs)


# Use only the positive half of the spectrum
pos_mask = fft_freqs >= 0
fft_freqs = fft_freqs[pos_mask]
fft_vals = np.abs(fft_vals[pos_mask]) * 2 / N   # magnitude

# Plot FFT magnitude

plt.figure(figsize=(10, 4))
plt.plot(fft_freqs, fft_vals)
plt.title("FFT of Received Signal")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Magnitude")
plt.xlim(0, Fs/2)  # Show only 0 → Nyquist
plt.tight_layout()
plt.show()
