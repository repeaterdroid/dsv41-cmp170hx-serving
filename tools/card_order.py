#!/usr/bin/env python3
"""Card order for tensor-parallel groups, from the PCIe topology (standard library only).

  card_order.py [--tp N] [--explain]

Prints the NVIDIA GPUs as CUDA indices under CUDA_DEVICE_ORDER=PCI_BUS_ID (the nvidia-smi
order), grouped by the PCIe switch each card is plugged into, e.g. 0,1,6,7,2,3,4,5. Used as
CUDA_VISIBLE_DEVICES, the first N cards are tensor-parallel group (pipeline stage) 0, the next N
group 1, and so on, so a group's all-reduces stay inside one switch where the machine allows it
and only the hand-off between groups crosses to the next switch. A step makes about two
all-reduces per layer inside each group and one hand-off per group, so that is the cheap way
round; the cards' link widths play no part.

A switch is recognised by its PCIe Device Serial Number, which every function of one switch chip
shares (nested virtual switches inside a chip included). Reading it needs root: the script
tries the PCI config space, then `sudo -n lspci`. Without it, or on machines without switches,
the order is plain PCI bus order.

--tp N      say (on stderr) when a group of N cards cannot sit on one switch
--explain   list the switches and their cards on stderr
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

DEVICES = Path("/sys/bus/pci/devices")
BDF = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")


def key(bdf):
    domain, bus, rest = bdf.split(":")
    dev, fn = rest.split(".")
    return int(domain, 16), int(bus, 16), int(dev, 16), int(fn, 16)


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def gpus():
    """NVIDIA display-class functions in PCI bus order: their position is the CUDA index."""
    found = [d.name for d in DEVICES.iterdir()
             if BDF.match(d.name) and read(d / "vendor") == "0x10de" and read(d / "class").startswith("0x03")]
    return sorted(found, key=key)


def ancestors(bdf):
    """The bridges above a function, nearest first."""
    parts = [p for p in (DEVICES / bdf).resolve().parts if BDF.match(p)]
    return parts[-2::-1]


def serial_from_config(bdf):
    """Device Serial Number from the extended capability list (ID 0x0003), or None."""
    try:
        data = (DEVICES / bdf / "config").read_bytes()
    except OSError:
        return None
    offset, seen = 0x100, set()
    while 0x100 <= offset <= len(data) - 12 and offset not in seen:
        seen.add(offset)
        header = int.from_bytes(data[offset:offset + 4], "little")
        if header in (0, 0xFFFFFFFF):
            break
        if header & 0xFFFF == 0x0003:
            return "-".join(f"{b:02x}" for b in reversed(data[offset + 4:offset + 12]))
        offset = header >> 20
    return None


def serials_from_lspci():
    """BDF -> Device Serial Number for every function that reports one, through sudo."""
    try:
        text = subprocess.run(["sudo", "-n", "lspci", "-D", "-vv"], capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    found, current = {}, None
    for line in text.splitlines():
        head = line.split(" ", 1)[0]
        if BDF.match(head):
            current = head
        elif current and "Device Serial Number" in line:
            found[current] = line.rsplit(" ", 1)[-1].lower()
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tp", type=int, default=0)
    ap.add_argument("--explain", action="store_true")
    a = ap.parse_args()
    cards = gpus()
    if not cards:
        sys.exit("no NVIDIA GPU found under /sys/bus/pci/devices")
    paths = {c: ancestors(c) for c in cards}
    bridges = sorted({b for p in paths.values() for b in p}, key=key)
    serial = {b: serial_from_config(b) for b in bridges}
    if not any(serial.values()):
        serial = dict.fromkeys(bridges) | {b: s for b, s in serials_from_lspci().items() if b in bridges}
    groups = {}
    for index, card in enumerate(cards):
        switch = next((serial[b] for b in paths[card] if serial.get(b)), None)
        groups.setdefault(switch or "no switch", []).append(index)
    if list(groups) == ["no switch"] and a.explain:
        print("no switch serial number readable (root needed) or no switch: PCI bus order", file=sys.stderr)
    order = [i for members in groups.values() for i in members]
    if a.explain:
        for switch, members in groups.items():
            buses = ",".join(cards[i].split(":")[1] for i in members)
            print(f"switch {switch}: GPUs {','.join(map(str, members))} (buses {buses})", file=sys.stderr)
    if a.tp > 1:
        where = {i: s for s, members in groups.items() for i in members}
        for start in range(0, len(order) - len(order) % a.tp, a.tp):
            stage = order[start:start + a.tp]
            if len({where[i] for i in stage}) > 1:
                print(f"note: cards {','.join(map(str, stage))} form one group of {a.tp} across "
                      f"{len({where[i] for i in stage})} switches", file=sys.stderr)
    print(",".join(map(str, order)))


if __name__ == "__main__":
    main()
