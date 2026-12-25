#!/usr/bin/env python3
"""
check_geometry.py: check a detector's ACTS geometry and material map, inside the ACTS image:

    singularity exec acts-base-48.2.0.sif acts-python scripts/acts/check_geometry.py \
        --geometry <tgeo.root> --geometry_config <config.json> [--material_map <material.json>]

Prints surfaces per ACTS volume, how many carry material and material-map entries without a surface or material, with
ACTS's full build log.
"""
import argparse
import collections
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from acts_worker import build_tracking_geometry  # noqa: E402


def geometry_id(surface):
    """(volume, boundary, layer, approach, sensitive, extra) of a surface's geometry identifier."""
    gid = surface.geometryId
    return gid.volume, gid.boundary, gid.layer, gid.approach, gid.sensitive, gid.extra


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--geometry", required=True, help="TGeo ROOT file")
    parser.add_argument("--geometry_config", required=True, help="ACTS TGeo JSON configuration")
    parser.add_argument("--material_map", default=None, help="ACTS JSON material map; none = geometry only")
    args = parser.parse_args()

    t0 = time.perf_counter()
    _, geometry = build_tracking_geometry(args.geometry, args.geometry_config, args.material_map)
    print(f"geometry built in {time.perf_counter() - t0:.1f} s from {args.geometry}")

    surfaces = []
    geometry.visitSurfaces(surfaces.append, False)
    by_volume, with_material, ids_with_material = collections.Counter(), collections.Counter(), set()
    ids = set()                     # every surface's
    for surface in surfaces:
        gid = geometry_id(surface)
        vol, app, sen = gid[0], gid[3], gid[4]
        kind = "sensitive" if sen else ("approach" if app else "layer/other")
        by_volume[(vol, kind)] += 1
        ids.add(gid)
        if surface.surfaceMaterial is not None:
            with_material[(vol, kind)] += 1
            ids_with_material.add(gid)
    print(f"{len(surfaces)} surfaces visited (sensitive and passive)")
    print(f"  {'volume':>6} {'kind':12} {'surfaces':>9} {'with material':>14}")
    for key in sorted(by_volume):
        print(f"  {key[0]:6d} {key[1]:12} {by_volume[key]:9d} {with_material[key]:14d}")

    if args.material_map:
        with open(args.material_map) as f:
            entries = json.load(f)["Surfaces"]["entries"]
        keys = ("volume", "boundary", "layer", "approach", "sensitive", "extra")
        gid_of = lambda e: tuple(e.get(k, 0) for k in keys)  # noqa: E731
        unmatched = [e for e in entries if gid_of(e) not in ids]
        without = ids - ids_with_material
        bare = [e for e in entries if gid_of(e) in without]
        print(f"material map: {len(entries)} surface entries, {len(entries) - len(unmatched)} have a surface "
              f"({len(bare)} of them without material), {len(unmatched)} have none")
        for what, some in (("no surface for", unmatched), ("no material on", bare)):
            for e in some[:20]:
                print(f"  {what}", {k: e.get(k) for k in keys})
    return 0


if __name__ == "__main__":
    sys.exit(main())
