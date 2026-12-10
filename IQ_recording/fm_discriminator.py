import numpy as np
from scipy import signal
from scipy.io import wavfile

fs_in, fs_out = 25000, 48000
d = wavfile.read("iq_20261204_200708_145350kHz_span.wav")[1].astype(np.float64)
x = d[:, 0] + 1j * d[:, 1]

# channel filter to about +/-6 kHz (keeps the 4FSK levels, rejects noise)
taps = signal.firwin(201, 6000, fs=fs_in)
x = np.convolve(x, taps, mode="same")

x48 = signal.resample_poly(x, 48, 25)          # 25 kHz -> 48 kHz

# FM discriminator, then remove the common carrier offset
disc = np.angle(x48[1:] * np.conj(x48[:-1])) * fs_out / (2 * np.pi)
disc -= np.median(disc)

# scale so the outer DMR levels (about +/-1944 Hz) sit near half scale
audio = np.clip(disc / 4000.0, -1, 1)
wavfile.write("disc48k_20261204_200708_145350kHz.wav", fs_out, (audio * 32767).astype(np.int16))
