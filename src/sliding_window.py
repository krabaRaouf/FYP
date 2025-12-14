import numpy as np
from scipy import signal as sp_signal
from filters import filtered_data
import matplotlib.pyplot as plt

FS = 48000  # Sampling frequency

WINDOW_TIME = 0.75            # seconds
WINDOW_SAMPLES = int(WINDOW_TIME * FS )  # 36000 samples

HOP_TIME = 0.1                # seconds
HOP_SAMPLES = int(HOP_TIME * FS)   # 4800

BUFFER_SECONDS = 10
N_FRAMES = BUFFER_SECONDS / HOP_TIME   # 100
NBINS = 300   # fixed bins per window (paper uses 300)

class SlidingWindow:

    def __init__(self, window_size=WINDOW_SAMPLES, hop_size=HOP_SAMPLES):
        self.window_size = window_size
        self.hop_size = hop_size

        # Internal buffer
        self.buffer = np.zeros(window_size, dtype=np.float32)
        self.filled = 0
        self.accum = 0   # how many samples since last window

    def append(self, block):
        """
        Append a block of samples and yield any ready windows.
        """
        block = np.asarray(block, dtype=np.float32)
        outputs = []

        idx = 0
        L = len(block)

        # FIRST: fill buffer if not full
        if self.filled < self.window_size:
            need = self.window_size - self.filled
            take = min(need, L)

            self.buffer[self.filled:self.filled+take] = block[:take]
            self.filled += take
            self.accum += take
            idx += take

            if self.filled < self.window_size:
                return outputs  # still not enough to output a window

            # Buffer just became full → produce first window
            outputs.append(self.buffer.copy())
            self.accum = 0

        # NOW: buffer is full → slide with hop
        while idx < L:
            needed = self.hop_size - self.accum
            remaining = L - idx

            if remaining < needed:
                # Not enough to complete hop step
                self._slide(block[idx:])
                self.accum += remaining
                break

            # Consume exactly what we need for next hop
            self._slide(block[idx:idx+needed])
            idx += needed
            outputs.append(self.buffer.copy())  # produce window
            self.accum = 0

        return outputs

    def _slide(self, new_samples):
        """
        Slide the internal buffer left and append new samples.
        """
        n = len(new_samples)

        if n >= self.window_size:
            # Rare case: block is bigger than window
            self.buffer[:] = new_samples[-self.window_size:]
        else:
            self.buffer[:-n] = self.buffer[n:]
            self.buffer[-n:] = new_samples

sw = SlidingWindow()  # uses 36000 window, 4800 hop automatically

all_windows = []      # save windows here (optional)

# feed the filtered data in blocks (simulate streaming)
BLOCK = 2048
for i in range(0, len(filtered_data), BLOCK):
    block = filtered_data[i:i+BLOCK]
    windows = sw.append(block)

    for w in windows:
        all_windows.append(w)      # w is shape (36000,)
# Now all_windows contains the sliding windows of data 
      

