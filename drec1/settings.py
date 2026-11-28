"""Settings saved on exit and restored on start. The file is in the working directory."""

import json
import os
import sys


SETTINGS_NAME = "drec1_settings.json"      # saved on exit and read on start, in the folder PNG images go to


def load_settings():
    """Settings saved by the last run, read from the working directory. {} if there is no usable file."""
    path = os.path.join(os.getcwd(), SETTINGS_NAME)
    if not os.path.isfile(path):
        return {}
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        print(f"warning: ignoring {path} ({e})", file=sys.stderr)
        return {}
    if not isinstance(data, dict):
        print(f"warning: ignoring {path} (not a settings object)", file=sys.stderr)
        return {}
    return data
