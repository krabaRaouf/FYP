import time
import os
import queue
import sounddevice as sd
import numpy as np

# --- Device Setup (Adjust as needed) ---
# Check the output of sd.query_devices() and set the correct indices
sd.default.device = (0, 1)  # (input device, output device) 

# -----------------------------
# Parameters (I/O)
# -----------------------------
Fs = 48000        # Sampling rate
f_c = 20000       # Pulse frequency (20 kHz)
T_p = 0.03        # Pulse duration (30 ms)
T_r = 0.2         # Pulse repetition interval (200 ms)
MONITORING_DURATION = 10 # Total duration to record in seconds
# -----------------------------

# -----------------------------
# Generate transmit pulse (The full cycle: pulse + silent gap)
# -----------------------------
t_pulse = np.arange(0, T_p, 1/Fs)
pulse = 0.8 * np.sin(2 * np.pi * f_c * t_pulse)
pulse *= np.hanning(len(pulse))
silent_samples = int(Fs * (T_r - T_p))
silent_gap = np.zeros(silent_samples)
transmit_signal = np.concatenate([pulse, silent_gap])

# -----------------------------
# Queue and Callback Setup
# -----------------------------
audio_queue = queue.Queue()
transmit_position = 0

def audio_callback(indata, outdata, frames, time_info, status):
    global transmit_position
    if status:
        print(f"Audio status: {status}") 

    # Handle circular buffer for transmission
    chunk_size = frames
    if transmit_position + chunk_size <= len(transmit_signal):
        out_chunk = transmit_signal[transmit_position:transmit_position + chunk_size]
        transmit_position += chunk_size
    else:
        remaining = len(transmit_signal) - transmit_position
        out_chunk = np.concatenate([
            transmit_signal[transmit_position:],
            transmit_signal[:chunk_size - remaining]
        ])
        transmit_position = chunk_size - remaining

    outdata[:, 0] = out_chunk
    audio_queue.put(indata[:, 0].copy()) # Record microphone input


def start_recording():
    global transmit_position
    transmit_position = 0
    recorded_data = []
    
    print(f"Starting monitoring... Recording {MONITORING_DURATION} seconds of audio.")

    try:
        with sd.Stream(
            samplerate=Fs,
            blocksize=1024,
            channels=(1, 1),
            dtype='float32',
            callback=audio_callback
        ):
            start_time = time.time()
            
            # Wait until the required duration is met
            while time.time() - start_time < MONITORING_DURATION:
                while not audio_queue.empty():
                    recorded_data.append(audio_queue.get())
                time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nRecording stopped by user")

    return np.concatenate(recorded_data)

# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    received_signal = start_recording()

    # ...existing code...
    if len(received_signal) > 0:
        # Save the data to the same directory as this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        file_name = os.path.join(script_dir, 'raw_ultrasound_echo.txt')
        np.savetxt(file_name, received_signal)
        
        print(f"\n--- Acquisition Complete ---")
        print(f"Recorded {len(received_signal)/Fs:.2f} seconds of audio.")
        print(f"Raw data saved to: {file_name}")
    else:
        print("No data received.")