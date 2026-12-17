"""
Generates a very dense traffic variant (grid_xhigh.rou.xml, ~4x vehicles of grid.rou.xml)
to test whether there is headroom where a fixed cycle starts to fail.
Each extra copy gets a different departure offset (0.7 s, 1.4 s, 2.1 s).

Usage:  python generate_heavy.py
"""
import os
import copy
import xml.etree.ElementTree as ET

project_path = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(project_path, "grid.rou.xml")
OUT = os.path.join(project_path, "grid_xhigh.rou.xml")
COPIES = 3          # extra copies per vehicle -> 4x total
OFFSET = 0.7        # seconds between copies

tree = ET.parse(SOURCE)
root = tree.getroot()
vehicles = root.findall("vehicle")
new_id = max(int(v.get("id")) for v in vehicles) + 1
for k in range(1, COPIES + 1):
    for src in vehicles:
        v = copy.deepcopy(src)
        v.set("id", str(new_id))
        v.set("depart", f"{float(src.get('depart')) + k * OFFSET:.2f}")
        root.append(v)
        new_id += 1

# keep vehicles sorted by depart time (required by SUMO)
others = [c for c in root if c.tag != "vehicle"]
veh = sorted(root.findall("vehicle"), key=lambda v: float(v.get("depart")))
for c in list(root):
    root.remove(c)
for c in others + veh:
    root.append(c)
tree.write(OUT, encoding="UTF-8", xml_declaration=True)
print(f"Saved: {OUT}  ({len(veh)} vehicles, original {len(vehicles)})")
