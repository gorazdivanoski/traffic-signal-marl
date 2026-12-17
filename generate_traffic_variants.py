"""
Generates traffic-density variants from the existing
grid.rou.xml, for evaluation under different traffic configurations

    grid_low.rou.xml   - ~50% of the vehicles (evenly removed over time)
    grid.rou.xml        - unchanged, serves as the "medium" reference
    grid_high.rou.xml   - ~2x vehicles (copies added with a small time offset)

Usage:
  python generate_traffic_variants.py

Then evaluate under each configuration:
  python evaluate.py --mode fixed   --route grid_low.rou.xml  --episodes 3
  python evaluate.py --mode trained --route grid_low.rou.xml  --model marl_ppo_traffic --episodes 3
  python evaluate.py --mode fixed   --route grid_high.rou.xml --episodes 3
  python evaluate.py --mode trained --route grid_high.rou.xml --model marl_ppo_traffic --episodes 3
"""
import os
import copy
import xml.etree.ElementTree as ET

project_path = os.path.dirname(os.path.abspath(__file__))
SOURCE = os.path.join(project_path, "grid.rou.xml")


def _sort_by_depart(root):
    """SUMO requires (or at least strongly recommends) vehicles to be sorted by
        depart time in the route file; this guarantees it after every change."""
    vehicles = root.findall('vehicle')
    for v in vehicles:
        root.remove(v)
    vehicles.sort(key=lambda v: float(v.get('depart')))
    for v in vehicles:
        root.append(v)


def generate_low_density(output_path, keep_every=2):
    """Sparser traffic: keeps every keep_every-th vehicle (evenly
        across the whole duration, not just one part of the hour)."""
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    vehicles = root.findall('vehicle')

    for i, vehicle in enumerate(vehicles):
        if i % keep_every != 0:
            root.remove(vehicle)

    _sort_by_depart(root)
    tree.write(output_path, encoding='UTF-8', xml_declaration=True)
    kept = len(root.findall('vehicle'))
    print(f"Saved: {output_path}  ({kept} vehicles out of {len(vehicles)})")


def generate_high_density(output_path, extra_fraction=1.0, offset_seconds=0.75):
    """Denser traffic: adds copies of the existing vehicles (same routes), with
        depart time shifted by offset_seconds, which approximately increases
        the density by extra_fraction (1.0 = doubles)."""
    tree = ET.parse(SOURCE)
    root = tree.getroot()
    vehicles = root.findall('vehicle')

    max_id = max(int(v.get('id')) for v in vehicles)
    new_id = max_id + 1
    num_extra = int(len(vehicles) * extra_fraction)

    for i in range(num_extra):
        src = vehicles[i % len(vehicles)]
        new_vehicle = copy.deepcopy(src)
        new_vehicle.set('id', str(new_id))
        orig_depart = float(src.get('depart'))
        new_vehicle.set('depart', f"{orig_depart + offset_seconds:.2f}")
        root.append(new_vehicle)
        new_id += 1

    _sort_by_depart(root)
    tree.write(output_path, encoding='UTF-8', xml_declaration=True)
    total = len(root.findall('vehicle'))
    print(f"Saved: {output_path}  ({total} vehicles out of {len(vehicles)})")


if __name__ == "__main__":
    generate_low_density(os.path.join(project_path, "grid_low.rou.xml"), keep_every=2)
    generate_high_density(os.path.join(project_path, "grid_high.rou.xml"), extra_fraction=1.0)
    print("\nThe original grid.rou.xml remains as the 'medium' traffic density for comparison.")