import numpy as np
from scipy import signal as sp_signal
import matplotlib.pyplot as plt
import os

# --- Signal Processing Parameters (FIXED to match paper) ---
Fs = 48000        # Sampling rate
f_c = 20000       # Center frequency
FILE_NAME = 'raw_ultrasound_echo.txt'

# Step 1: Profiling Parameters (CORRECTED)
# High-Pass Filter Cutoff (Hz) - MUST be 19kHz, not 500Hz!
HP_CUTOFF = 19000
WINDOW_TIME = 0.75    # 0.75 seconds window (from paper)
NPERSEG = int(WINDOW_TIME * Fs)  # 36000 samples (0.75s × 48kHz) - NOT 4096!
OVERLAP_RATIO = 0     # No overlap within single Welch

LOWER_BOUND = f_c - 200  # 19800 Hz
UPPER_BOUND = f_c + 200  # 20200 Hz

# Step 2: Compression Parameters
BUFFER_SECONDS = 10      # Need 10 seconds for autocorrelation
FRAME_TIME = 0.1         # Process every 0.1 seconds
N_FRAMES = 100  # 100 frames

# Circular buffer for PSD over time (300 bins × 100 time frames)
psd_buffer = np.zeros((300, N_FRAMES))  # Paper's 300×N matrix!
current_frame = 0

# Paper's grouping boundaries (from their MDL results)
GROUP_BOUNDARIES = [0, 36, 59, 93, 126, 159, 192, 225, 258, 281, 300]

# --- 1. Load Data ---
if not os.path.exists(FILE_NAME):
    print(f"Error: File '{FILE_NAME}' not found.")
    exit()

print(f"Loading data from '{FILE_NAME}'...")
received_signal = np.loadtxt(FILE_NAME, dtype=np.float32)

# Check if we have enough data for 10 seconds buffer
BUFFER_SIZE = Fs * BUFFER_SECONDS  # 480,000 samples for 10 seconds
if len(received_signal) < BUFFER_SIZE:
    print(
        f"Warning: Only {len(received_signal)/Fs:.1f}s of data, need {BUFFER_SECONDS}s")
    # Use what we have but pad or adjust
    BUFFER_SIZE = len(received_signal)

audio_buffer = received_signal[:BUFFER_SIZE]

# --- 2. High-Pass Filter (Fixed to 19kHz) ---
print("Applying 19kHz high-pass filter...")
ORDER = 5
nyquist = 0.5 * Fs
cutoff_norm = HP_CUTOFF / nyquist
b, a = sp_signal.butter(ORDER, cutoff_norm, btype='high', analog=False)
clean_signal = sp_signal.filtfilt(b, a, audio_buffer)

# --- 3. Process in Sliding Windows (Every 0.1s) ---
print(f"Processing {WINDOW_TIME}s windows every {FRAME_TIME}s...")

hop_samples = int(FRAME_TIME * Fs)  # 4800 samples (0.1s)
window_samples = NPERSEG  # 36000 samples (0.75s)

# Process each frame
for frame_idx in range(N_FRAMES):
    start_sample = frame_idx * hop_samples
    if start_sample + window_samples > len(clean_signal):
        break  # Not enough data

    # Extract window
    window_signal = clean_signal[start_sample:start_sample + window_samples]

    # Compute PSD (single periodogram, not averaged Welch)
    f, psd = sp_signal.welch(
        window_signal,
        fs=Fs,
        window='hann',
        nperseg=window_samples,  # Use entire window
        noverlap=0,              # No averaging
        scaling='density'
    )

    # Extract ±200Hz band (should give 300 bins)
    band_mask = (f >= LOWER_BOUND) & (f <= UPPER_BOUND)
    psd_band = psd[band_mask]

    # Verify we have 300 bins
    if len(psd_band) != 300:
        print(f"Warning: Got {len(psd_band)} bins, interpolating to 300")
        # Simple interpolation to get exactly 300 points
        psd_band = np.interp(
            np.linspace(LOWER_BOUND, UPPER_BOUND, 300),
            f[band_mask],
            psd_band
        )

    # Store in circular buffer
    psd_buffer[:, current_frame] = psd_band
    current_frame = (current_frame + 1) % N_FRAMES

# --- 4. Compression (Using Paper's Fixed Grouping) ---


def compress_psd_matrix(psd_matrix, boundaries):
    """
    Compress 300×N matrix to 10×N using paper's grouping
    """
    n_groups = len(boundaries) - 1

    compressed = np.zeros((n_groups, N_FRAMES))

    for g in range(n_groups):
        start = boundaries[g]
        end = boundaries[g+1]
        # Average across bins in this group
        compressed[g, :] = np.mean(psd_matrix[start:end, :], axis=0)

    return compressed

# Get matrix in correct time order


def get_ordered_matrix(buffer, current_idx, n_frames):
    """Reorder circular buffer to chronological order"""
    indices = np.arange(current_idx, current_idx + n_frames) % n_frames
    return buffer[:, indices]


# doesn't matter "his bad"
# Get ordered matrix (oldest to newest)
ordered_psd = get_ordered_matrix(psd_buffer, current_frame, N_FRAMES)

# Compress to 10 groups
compressed_psd = compress_psd_matrix(ordered_psd, GROUP_BOUNDARIES)
print(
    f"Compressed matrix shape: {compressed_psd.shape} (10 groups × {N_FRAMES} time frames)")
# not important "I AM ABSULUTELY RIGHT"
# --- 5. Autocorrelation Analysis (Paper's Step 3) ---


def compute_autocorrelation(signal):
    """Compute normalized autocorrelation"""
    n = len(signal)
    autocorr = np.correlate(signal, signal, mode='full')[n-1:]
    autocorr = autocorr / autocorr[0]  # Normalize
    return autocorr


def find_breathing_periodicity(compressed_matrix):
    periodic_groups = []

    for g in range(compressed_matrix.shape[0]):
        time_series = compressed_matrix[g, :]
        autocorr = compute_autocorrelation(time_series)

        # Step 1: Find ALL significant peaks in autocorrelation
        all_peaks = []
        for i in range(1, len(autocorr)-1):
            if (autocorr[i] > autocorr[i-1] and
                autocorr[i] > autocorr[i+1] and
                    autocorr[i] > 0.3):  # Minimum peak height
                all_peaks.append(i)  # i = lag in samples

        # Step 2: Check if peaks follow breathing pattern
        if len(all_peaks) >= 2:
            # Convert peaks to time (seconds)
            peak_times = [p * 0.1 for p in all_peaks]  # 0.1s per sample

            # Calculate intervals between consecutive peaks
            intervals = [peak_times[i+1] - peak_times[i]
                         for i in range(len(peak_times)-1)]

            # Check if intervals are in breathing range (2-5 seconds)
            breathing_intervals = all(2.0 <= interval <= 5.0
                                      for interval in intervals)

            # Check if amplitudes decrease (breathing pattern)
            decreasing_amps = all(autocorr[all_peaks[i]] > autocorr[all_peaks[i+1]]
                                  for i in range(len(all_peaks)-1))

            # Step 3: Paper's criteria: 2-7 peaks in 10s window
            # (which matches 2-5 second breathing rate)
            if (2 <= len(all_peaks) <= 7 and
                breathing_intervals and
                    decreasing_amps):
                periodic_groups.append(g)

    return periodic_groups


# Find periodic groups
periodic_groups = find_breathing_periodicity(compressed_psd)
print(
    f"Periodic groups detected: {len(periodic_groups)} (Groups: {periodic_groups})")

# --- 6. Breathing Detection ---
if len(periodic_groups) >= 3:
    print("✓ BREATHING DETECTED!")
    # Sum periodic groups for breathing waveform
    breathing_wave = np.sum(compressed_psd[periodic_groups, :], axis=0)

    # Find breath peaks (exhalations)
    peaks = []
    for i in range(1, len(breathing_wave)-1):
        if breathing_wave[i] > breathing_wave[i-1] and breathing_wave[i] > breathing_wave[i+1]:
            peaks.append(i)

    print(f"Detected {len(peaks)} breaths in {BUFFER_SECONDS} seconds")
    if peaks:
        breath_rate = len(peaks) / (BUFFER_SECONDS / 60)  # breaths per minute
        print(f"Estimated breath rate: {breath_rate:.1f} breaths/min")
else:
    print("✗ No breathing detected")

# --- 7. Visualization ---
fig, axes = plt.subplots(3, 1, figsize=(12, 10))

# Plot 1: PSD of first window
f, psd_first = sp_signal.welch(
    clean_signal[:window_samples],
    fs=Fs,
    window='hann',
    nperseg=window_samples,
    noverlap=0,
    scaling='density'
)
band_mask = (f >= LOWER_BOUND) & (f <= UPPER_BOUND)
axes[0].semilogy(f[band_mask], psd_first[band_mask], 'b-')
axes[0].axvline(f_c, color='r', linestyle='--', alpha=0.5)
axes[0].set_title('Single PSD Window (19800-20200 Hz)')
axes[0].set_xlabel('Frequency (Hz)')
axes[0].set_ylabel('PSD (V²/Hz)')
axes[0].grid(True)

# Plot 2: Compressed groups over time
time_axis = np.arange(N_FRAMES) * FRAME_TIME
for g in range(compressed_psd.shape[0]):
    color = 'green' if g in periodic_groups else 'gray'
    axes[1].plot(time_axis, compressed_psd[g, :], color=color,
                 alpha=0.5, label=f'Group {g+1}' if g < 3 else None)
axes[1].set_title(
    f'Compressed PSD Groups Over Time ({len(periodic_groups)} periodic)')
axes[1].set_xlabel('Time (s)')
axes[1].set_ylabel('Average PSD')
axes[1].grid(True)
if len(periodic_groups) > 0:
    axes[1].legend()

# Plot 3: Breathing waveform if detected
if len(periodic_groups) >= 3:
    axes[2].plot(time_axis, breathing_wave, 'b-', label='Breathing waveform')
    axes[2].plot(time_axis[peaks], breathing_wave[peaks],
                 'ro', label='Breath peaks')
    axes[2].set_title(
        f'Breathing Detection ({len(peaks)} breaths, {breath_rate:.1f} bpm)')
    axes[2].set_xlabel('Time (s)')
    axes[2].set_ylabel('Signal Strength')
    axes[2].grid(True)
    axes[2].legend()
else:
    axes[2].text(0.5, 0.5, 'No Breathing Detected', ha='center',
                 va='center', transform=axes[2].transAxes)
    axes[2].set_title('Breathing Detection')

plt.tight_layout()
plt.show()
