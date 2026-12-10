
#!/usr/bin/env python3
"""
Decode hex-encoded packets and extract GPS position/time
from embedded NMEA GPRMC sentences.
"""

import sys
import re


def hex_to_bytes(hex_string):
    cleaned = re.sub(r'[\s:-]', '', hex_string)
    return bytes.fromhex(cleaned)


def extract_gps(data):
    # Convert packet to ASCII, ignoring binary bytes
    ascii_data = data.decode('ascii', errors='ignore')


    # Find GPRMC sentence, allowing optional surrounding characters
    match = re.search(
        r'\$GPRMC,([^\r\n*]+)\*([0-9A-Fa-f]{2})',
        ascii_data
    )

    if not match:
        return None

    sentence = match.group(0)
    fields = sentence.split(',')

    if len(fields) < 10:
        return None

    try:
        time_utc = fields[1]
        status = fields[2]

        if status != 'A':
            return None

        lat_raw = float(fields[3])
        lat_dir = fields[4]

        lon_raw = float(fields[5])
        lon_dir = fields[6]

        date_raw = fields[9]

        # Convert NMEA degrees/minutes to decimal degrees
        latitude = int(lat_raw / 100) + (lat_raw % 100) / 60
        longitude = int(lon_raw / 100) + (lon_raw % 100) / 60

        if lat_dir == 'S':
            latitude = -latitude

        if lon_dir == 'W':
            longitude = -longitude

        # Format UTC time and date
        time_formatted = (
            f"{time_utc[0:2]}:{time_utc[2:4]}:"
            f"{time_utc[4:]}"
        )

        date_formatted = (
            f"{date_raw[0:2]}/{date_raw[2:4]}/"
            f"{date_raw[4:6]}"
        )

        return {
            'time': time_formatted,
            'date': date_formatted,
            'latitude': latitude,
            'longitude': longitude
        }

    except (ValueError, IndexError):
        return None


def main():
    if len(sys.argv) > 1:
        hex_input = ' '.join(sys.argv[1:])
    else:
        hex_input = input("Enter hex string: ")

    try:
        packet = hex_to_bytes(hex_input)
        gps = extract_gps(packet)

        if gps is None:
            ascii_data = packet.decode('ascii', errors='ignore')
            print(ascii_data)
        else:
            print(f"GPS date: {gps['date']}")
            print(f"GPS time (UTC): {gps['time']}")
            print(
                f"Latitude:  {gps['latitude']:.6f}"
            )
            print(
                f"Longitude: {gps['longitude']:.6f}"
            )
            print(f"( {gps['latitude']:.6f} , {gps['longitude']:.6f} )")

    except ValueError as e:
        print(f"Invalid hex input: {e}")


if __name__ == "__main__":
    main()
