#!/usr/bin/env python3
"""
sphenix_records.py: sPHENIX's reconstructed vertices as a head's record, for compare_vertexing.py --records and
vertexing/scores.py:

    python scripts/sphenix/sphenix_records.py --vertices <data_root>/vertices_test.npz --stored <idxlist.npy> \
        --reference <a head's .npz> [<its next part> ...] --out <sphenix.npz>

--vertices: spacepoints_to_dataset.py's file. --stored: the data set's event number of each of the reference's events
(TPCBatchDataset.idxlist, saved with numpy). --reference: a head's record of the same events, its parts in event order;
has_pv, true_pv and true_z are copied from it.

An event's PV is sPHENIX's vertex with the most tracks, the first of equals; NaN without a vertex. n_vertices: how many
sPHENIX found.
"""
import argparse

import numpy as np

TRUTH = ("has_pv", "true_pv", "true_z")


def sphenix_record(vertices, stored, reference, tolerance=0.01):
    """
    The record of the events stored (N,) of vertices (spacepoints_to_dataset.py's arrays): the reference's TRUTH,
    reco_pv (N, 3) and reco_z (N,) in cm, n_vertices (N,). ValueError where the reference holds other events: another
    number of them, or true PVs more than tolerance (cm) apart along an axis.
    """
    has_pv = reference["has_pv"]
    if len(has_pv) != len(stored):
        raise ValueError(f"the reference holds {len(has_pv)} events, stored {len(stored)}")
    apart = np.abs(vertices["truth_pv"][stored] - reference["true_pv"])[has_pv]
    if not (apart <= tolerance).all():
        raise ValueError(f"not the same events: {(~(apart <= tolerance).all(axis=1)).sum()} true PVs differ")
    position = np.stack([vertices[f"reco_{axis}"] for axis in "xyz"], axis=1)
    first = np.cumsum(vertices["reco_n"]) - vertices["reco_n"]
    reco_pv = np.full((len(stored), 3), np.nan)
    for row, event in enumerate(stored):
        tracks = vertices["reco_ntracks"][first[event]:first[event] + vertices["reco_n"][event]]
        if len(tracks):
            reco_pv[row] = position[first[event] + np.argmax(tracks)]
    reco_pv[~np.isfinite(reco_pv).all(axis=1)] = np.nan
    return {**{key: reference[key] for key in TRUTH}, "reco_pv": reco_pv, "reco_z": reco_pv[:, 2],
            "n_vertices": vertices["reco_n"][stored]}


def main(argv=None):
    parser = argparse.ArgumentParser(description="sPHENIX's vertices as a head's record")
    parser.add_argument("--vertices", required=True, help="spacepoints_to_dataset.py's vertices_<split>.npz")
    parser.add_argument("--stored", required=True, help=".npy: the data set's event number of each reference event")
    parser.add_argument("--reference", required=True, nargs="+", help="a head's record, its parts in event order")
    parser.add_argument("--out", required=True, help="the .npz written")
    args = parser.parse_args(argv)
    parts = [np.load(path) for path in args.reference]
    record = sphenix_record(dict(np.load(args.vertices)), np.load(args.stored),
                            {key: np.concatenate([part[key] for part in parts]) for key in TRUTH})
    np.savez(args.out, **record)
    found = np.isfinite(record["reco_z"])
    print(f"{len(found)} events, sPHENIX found a vertex in {found.sum()} -> {args.out}")


if __name__ == "__main__":
    main()
