"drec1" is a tool to receive, view, and record a few different digital signal formats using a USB connected SDR device. 
It works with an old generic RTL tuner labelled "USB HDTV Stick", a more recent "Nooelec" device, and the Airspy HF+ Discovery. 
It potentially works with any USB device that has the RTL2832U chip, they start under $20.

Here is the program showing a 4 second FM-modulated FSK signal being received.
![FM FSK signal](drec1_FM_FSK.png)

# drec1: file guide

drec1 is a live spectrum, waterfall and decoding program for SDR receivers (Airspy HF+ and RTL-SDR).
It works on Linux and Windows. On Windows you will also need `airspyhf.dll` to use the Airspy HF+ SDR device, 
or `librtlsdr.dll` if you use a RTL-SDR device. You may also need `libusb-1.0.dll` and `pthreadVC2.dll` depending
on your Windows configuration.
Start the program from the folder that holds the `drec1` package with `python drec1.py`.

## Top level

| File | Purpose |
|---|---|
| `drec1.py` | Launcher. Run from the folder that holds the package. |
| `sdr_scan.py` | Standalone utility. Lists USB devices and identifies known SDR receivers. It does not use the drec1 package. |

## The `drec1` package

| File | Purpose |
|---|---|
| `drec1/__init__.py` | Package name and version number. |
| `drec1/__main__.py` | Lets the package run with `python -m drec1`. |
| `drec1/cli.py` | Command-line options and startup. |
| `drec1/settings.py` | Saves settings on exit and restores them at start. The file is kept in the working directory. |

### `drec1/devices/`: receiver drivers

| File | Purpose |
|---|---|
| `devices/__init__.py` | Chooses a receiver driver from the `--device` option. |
| `devices/base.py` | The interface the GUI and DSP code use. A new receiver needs only a driver that follows it. |
| `devices/airspyhf.py` | Airspy HF+ driver, through a ctypes binding to libairspyhf. |
| `devices/rtlsdr.py` | RTL-SDR driver, through a ctypes binding to librtlsdr. |

### `drec1/dsp/`: signal processing, decoders and recorders

No file in this folder imports Qt.

| File | Purpose |
|---|---|
| `dsp/__init__.py` | Describes the folder. |
| `dsp/ring.py` | Sample ring buffer between the receiver's USB callback and the GUI thread. |
| `dsp/analyzer.py` | Spectrum and waterfall rows, time averaging and the background tracker. |
| `dsp/speaker.py` | AM, FM and USB demodulation to 48 kS/s audio for the speaker, with squelch. |
| `dsp/record.py` | Triggered recorders. IQ is written as float WAV; demodulated audio as 16-bit WAV. Both use the pre-roll and post-roll timing set in Settings. |
| `dsp/spurmap.py` | Spur map: sweeps 144 to 148 MHz and records the receiver's own spurs, so they can be subtracted. |
| `dsp/monitor.py` | Continuous sweep of 144 to 148 MHz that logs signals. Audio recording is off by default (`MON_AUDIO`). |
| `dsp/chanscan.py` | Channel scan: tunes to each frequency in `scan_list.csv`, records up to 4 s of any FM signal above threshold, and moves on. |
| `dsp/track.py` | Track mode: follows each signal across waterfall rows and logs every transmission. |
| `dsp/txtest.py` | Tx Test: finds transmissions in the spectrum and reports peak, width, SNR and duration. |
| `dsp/morse.py` | CW decoder for keyed carriers, and an FM decoder for keyed 400 Hz tones on the sidebands. |
| `dsp/wwv.py` | WWV timing: tone and marker detection, one summary per UTC minute, and 10 s captures. |
| `dsp/timecode.py` | WWV 100 Hz BCD time code decoder. |

### `drec1/ft8/`: FT8 and FT4

| File | Purpose |
|---|---|
| `ft8/__init__.py` | FT8 and FT4 decoding and message parsing. |
| `ft8/decode.py` | Writes one slot to WAV, runs the WSJT-X `jt9` decoder, and parses its output. |
| `ft8/messages.py` | Parses callsigns, grid squares, signal reports and distances. |

### `drec1/fsk16/`: FSK16-128 audio modem

| File | Purpose |
|---|---|
| `fsk16/__init__.py` | Waveform library and streaming monitor. |
| `fsk16/core.py` | Shared definitions: waveform, error correction, interleaving, field packing and detection. Copied unchanged from `fsk16.py`. |
| `fsk16/monitor.py` | Watches the FM audio for each frame's opening sweep, decodes the frame and logs it. |

### `drec1/gui/`: the Qt interface

| File | Purpose |
|---|---|
| `gui/__init__.py` | Describes the Qt interface folder. |
| `gui/main_window.py` | Main window: spectrum, waterfall, all controls, and the mode, decoding and recording logic. This is the largest file. |
| `gui/widgets.py` | Small widgets: the tuned-frequency entry and the waterfall's UTC and audio-offset axes. |
| `gui/decodes.py` | Decode log, in one or two panes, with a pop-out window. Passes decoder output from worker threads to the GUI. |
| `gui/picker.py` | Dialog for choosing one receiver when several are connected. |
| `gui/spur_window.py` | Spur map viewer: stored spur points, the clusters they form, and the sweep log. |
| `gui/stats.py` | FT8 per-callsign statistics window. |
| `gui/wwv_window.py` | WWV timing table: one row per UTC minute. |
| `gui/fm_plot.py` | FM level plot: comb level against time, with the key threshold and decoded characters. |

## Files created at run time

These are written in the working directory, not stored in the zip.

| File | Contents |
|---|---|
| `drec1_settings.json` | Saved settings, written on exit and read on start. |
| `monitor_log.txt` | Monitor sweep log. |
| `chanscan_log.txt` | Channel scan log. |
| `scan_list.csv` | Input for the channel scan: a header `freq` and one frequency in MHz per line. You provide this file. |
| `iq_*.wav`, `audio_*.wav` | Recordings, each with a `_info.json` sidecar where one is written. |
