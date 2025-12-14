import os
import numpy as np
from scipy import signal as sp_signal
import matplotlib.pyplot as plt


FILE_NAME = 'raw_ultrasound_echo.txt'
fs = 48000  # Sampling rate
fc = 20000  # Carrier frequency

# --- 1. Load Data ---
if not os.path.exists(FILE_NAME):
    raise FileNotFoundError(f"File '{FILE_NAME}' not found.")

print(f"Loading data from '{FILE_NAME}'...")
received_signal = np.loadtxt(FILE_NAME, dtype=np.float32)

# --- 2. Narrow Band-Pass Filter (±200 Hz around carrier) ---
bp_low = (fc - 200) / (fs / 2)
bp_high = (fc + 200) / (fs / 2)

b, a = sp_signal.butter(4, [bp_low, bp_high], btype='bandpass')
filtered_data = sp_signal.filtfilt(b, a, received_signal)

