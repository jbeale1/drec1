
import usb.core
import usb.util
import json
import argparse
from datetime import datetime


# Known SDR USB Vendor ID / Product ID combinations
SDR_DEVICES = {
    (0x0BDA, 0x2832): "RTL-SDR (Realtek RTL2832U)",
    (0x0BDA, 0x2838): "RTL-SDR (Realtek RTL2832U)",
    (0x0BDA, 0x2830): "RTL-SDR (Realtek RTL2832U)",
    (0x0BDA, 0x2831): "RTL-SDR (Realtek RTL2832U)",
    (0x1D50, 0x6089): "HackRF One",
    (0x1D50, 0x604B): "HackRF Jawbreaker",
    (0x04D8, 0xFB31): "SDRplay (possible)",
    (0x03EB, 0x800C): "Airspy HF+ (Discovery)",
    (0x1D50, 0x60A1): "Airspy R2 / Mini",
}


def safe_get_string(device, index):
    """Safely retrieve a USB string descriptor."""

    if not index:
        return None

    try:
        return usb.util.get_string(device, index)
    except Exception:
        return None


def get_usb_configuration(device):
    """Safely retrieve active USB configuration."""

    try:
        config = device.get_active_configuration()
        return config.bConfigurationValue
    except Exception:
        return None


def identify_sdr(device):
    """Identify SDR using USB VID/PID."""

    return SDR_DEVICES.get(
        (device.idVendor, device.idProduct),
        None
    )


def detect_usb_devices(show_all=False):

    results = []

    print("=" * 65)
    print("USB DEVICE DETECTION")
    print("=" * 65)

    try:
        devices = list(usb.core.find(find_all=True))
    except Exception as e:
        print(f"USB enumeration error: {e}")
        return results

    if not devices:
        print("No USB devices detected.")
        return results

    for device in devices:

        vid = device.idVendor
        pid = device.idProduct

        sdr_type = identify_sdr(device)

        # By default, skip devices not recognized as SDRs
        if not show_all and sdr_type is None:
            continue

        manufacturer = safe_get_string(
            device, device.iManufacturer
        )

        product = safe_get_string(
            device, device.iProduct
        )

        serial = safe_get_string(
            device, device.iSerialNumber
        )

        info = {
            "vendor_id": f"0x{vid:04X}",
            "product_id": f"0x{pid:04X}",
            "manufacturer": manufacturer,
            "product": product,
            "serial_number": serial,
            "sdr_identification": sdr_type,
            "usb_bus": getattr(device, "bus", None),
            "usb_address": getattr(device, "address", None),
            "usb_configuration": get_usb_configuration(device),
        }

        results.append(info)

        print("\n" + "-" * 65)
        print(f"VID:          0x{vid:04X}")
        print(f"PID:          0x{pid:04X}")
        print(f"Manufacturer: {manufacturer}")
        print(f"Product:      {product}")
        print(f"Serial:       {serial}")
        print(f"Identification: {sdr_type or 'Unknown USB device'}")
        print(f"USB Bus:      {info['usb_bus']}")
        print(f"USB Address:  {info['usb_address']}")

        if sdr_type:
            print("\n*** POSSIBLE SDR RECEIVER DETECTED ***")

    return results


def main():

    parser = argparse.ArgumentParser(
        description="USB SDR device detection utility"
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Show all USB devices, not just SDRs"
    )

    parser.add_argument(
        "--json",
        action="store_true",
        help="Save results to usb_devices.json"
    )

    args = parser.parse_args()

    devices = detect_usb_devices(show_all=args.all)

    print("\n" + "=" * 65)

    if args.all:
        print(f"Total USB devices displayed: {len(devices)}")
    else:
        print(f"SDR devices detected: {len(devices)}")

    if not devices:
        print("No matching devices found.")

    if args.json:

        output = {
            "scan_time": datetime.now().isoformat(),
            "device_count": len(devices),
            "devices": devices
        }

        with open("usb_devices.json", "w") as f:
            json.dump(output, f, indent=4)

        print("Results saved to usb_devices.json")


if __name__ == "__main__":
    main()
