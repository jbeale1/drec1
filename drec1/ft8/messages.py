"""FT8/FT4 message parsing: callsigns, grid squares, signal reports and distances."""

import math
import re


MY_GRID = "CN85"                # own Maidenhead grid square, for distances in the hover popup

GRID_RE = re.compile(r"^[A-R]{2}[0-9]{2}(?:[A-X]{2})?$")

CALL_TOKEN_RE = re.compile(r"^[A-Z0-9/]{3,}$")


def is_callsign(tok):
    return (CALL_TOKEN_RE.match(tok) is not None
            and any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok)
            and GRID_RE.match(tok) is None)


def sending_call(msg):
    """Callsign of the station that sent a decoded message, or None (e.g. hashed calls)."""
    toks = msg.split()
    if len(toks) < 2:
        return None
    if toks[0] == "CQ":                                  # CQ [modifier] CALL [GRID]
        cands = [t for t in toks[1:] if is_callsign(t)]
        tok = cands[0] if cands else None
    else:                                                # TO FROM [REPORT|GRID|RR73|73]
        tok = toks[1]
    return tok if tok is not None and is_callsign(tok) else None


def sending_grid(msg):
    """Grid square sent by the station that sent a decoded message, or None."""
    toks = msg.split()
    if len(toks) < 3 or toks[-1] == "RR73" or GRID_RE.match(toks[-1]) is None:
        return None
    return toks[-1]


REPORT_RE = re.compile(r"^R?[+-]\d{1,2}$")


def report_to(msg):
    """Callsign a 'TO FROM REPORT' message is addressed to, if it carries a signal report, else None."""
    toks = msg.split()
    if len(toks) != 3 or toks[0] == "CQ" or REPORT_RE.match(toks[2]) is None:
        return None
    if not (is_callsign(toks[0]) and is_callsign(toks[1])):
        return None
    return toks[0]


EARTH_RADIUS_MI = 3958.8


def grid_center(grid):
    """(lat, lon) in degrees of the centre of a 4- or 6-character Maidenhead grid."""
    g = grid.upper()
    lon = (ord(g[0]) - 65) * 20 - 180 + int(g[2]) * 2
    lat = (ord(g[1]) - 65) * 10 - 90 + int(g[3])
    if len(g) == 6:
        lon += (ord(g[4]) - 65) * 5 / 60 + 2.5 / 60
        lat += (ord(g[5]) - 65) * 2.5 / 60 + 1.25 / 60
    else:
        lon += 1
        lat += 0.5
    return lat, lon


def grid_distance_miles(grid_a, grid_b):
    """Great-circle distance in miles between the centres of two grid squares."""
    lat1, lon1 = (math.radians(v) for v in grid_center(grid_a))
    lat2, lon2 = (math.radians(v) for v in grid_center(grid_b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * EARTH_RADIUS_MI * math.asin(math.sqrt(h))
