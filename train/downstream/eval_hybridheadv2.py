#!/usr/bin/env python3
"""
Run HybridHeadV2 (vertexing/hybridheadv2.py) on events, backbone included, and write their vertices. Run from
train/downstream:

    python eval_hybridheadv2.py --checkpoint <pair_head/checkpoint.pt> --pretrained_ckpt <backbone.ckpt> \\
        --detector <detector file> --data_root_test <data> --root_dir <folder>

Kind: reconstruction. The data are the track finder's (TPCBatchDataset's folder, split test). Its truth is never used,
only copied to the per-point file; data without truth need zeros in seg_target_test, reg_target_test and
pid_target_test, as many as hits. TPCBatchDataset leaves out events with more than 3200 hits
or 150 ids in seg_target.

Writes to --root_dir, <config>_eval_hybridheadv2_
    vertices.csv: a row per vertex: batch_idx, the event's place in this run, and event, its number in the data; kind:
        pv, pileup (further primary vertices: no errors), decay, pair or other; x, y, z (cm), their covariance (cm^2)
        and chi2; tracks: its tracks' pred_assignment; for the last three kinds also score, momentum px, py, pz (GeV),
        decay_length (cm, from the pv) and decay_length_significance. An event without a vertex has no row.
    per_point_data.csv: a row per hit, eval_track_finding.py's file (calculate_tracking_eff_purity.py reads it).
"""
import argparse
import csv
import os
import sys

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
from tqdm import tqdm

_HERE = os.path.dirname(os.path.abspath(__file__))
# fm4npp, cache_features
sys.path += [os.path.join(_HERE, "..", ".."), os.path.join(_HERE, "..", "..", "scripts")]

from loss import assign_points_to_masks
from track_vertex_trainer import PAIR_LISTS, load_hybridheadv2
from train_particle_head import live_events
from vertexing.particletruth import KINDS

POINT_COLUMNS = ("batch_idx", "point_idx", "E_norm", "eta_norm", "phi_norm", "r_norm", "px", "py", "pz", "vtx_x",
                 "vtx_y", "vtx_z", "charge", "energy", "seg_target", "pred_assignment", "confidence")
VERTEX_COLUMNS = ("batch_idx", "event", "kind", "x", "y", "z", "cov_xx", "cov_xy", "cov_xz", "cov_yy", "cov_yz",
                  "cov_zz", "chi2", "tracks", "score", "px", "py", "pz", "decay_length", "decay_length_significance")


def make_parser():
    parser = argparse.ArgumentParser(description="Run v2 on events and write their vertices")
    add = parser.add_argument
    add("--checkpoint", required=True, help="the trained pair step's checkpoint; it names the other two")
    add("--pretrained_ckpt", required=True, help="the backbone's checkpoint, the one v2 was trained on")
    add("--detector", required=True, help="detector file: field, beam line and hit errors")
    add("--data_root_test", required=True, help="the events' folder")
    add("--root_dir", required=True, help="folder for the outputs")
    add("--yaml_config", default=os.path.join(_HERE, "..", "..", "scripts", "configs", "mamba_tracking.yaml"),
        help="model file with the backbone's settings and the data's preprocessing")
    add("--config", default=None, help="its block (default: the one v2 was trained with)")
    add("--max_eval_events", type=int, default=20000, help="at most this many events, the first ones")
    add("--eval_batch_size", type=int, default=1, help="events per batch")
    add("--num_workers", type=int, default=2, help="processes that read the events")
    add("--sv_list", choices=tuple(PAIR_LISTS), default="decays",
        help="the secondary vertices: ranked by P(decay), or svs: by P(any kind)")
    add("--no-csv", dest="save_csv", action="store_false", help="without the per-point file")
    add("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def load_backbone(args):
    """The frozen backbone of --pretrained_ckpt."""
    from cache_features import build_backbone

    from fm4npp.utils import YParams
    return build_backbone(YParams(os.path.abspath(args.yaml_config), args.config), args.pretrained_ckpt, args.device)


def load_events(args):
    """The events (TPCBatchDataset); FileNotFoundError for a missing folder, which it would create."""
    for name in ("features", "seg_target", "reg_target", "pid_target"):
        if not os.path.isdir(path := os.path.join(args.data_root_test, f"{name}_test")):
            raise FileNotFoundError(f"{path} (data without truth need zeros in the target folders)")
    return live_events(args, args.data_root_test, "test", args.max_eval_events)


def collate(batch):
    """points (B, N, 4), padded with -100, mask (B, N) of the real hits, each event's truth ids (N,) and reg (N, 8)."""
    points, targets, _, reg = zip(*batch, strict=True)
    points = [p.reshape(-1, p.shape[-1]) for p in points]
    n_hits = torch.tensor([len(p) for p in points])
    padded = pad_sequence(points, batch_first=True, padding_value=-100)
    return padded, torch.arange(padded.shape[1]) < n_hits[:, None], [t.flatten() for t in targets], [
        r.reshape(-1, r.shape[-1]) for r in reg]


def backbone_features(model, points, layer_weights):
    """The backbone's features (L, B, N, D) of points, as v2 was trained on: with layer_weights their sum, L = 1."""
    features = torch.stack(model(points, return_z=True)[1]).float()
    if layer_weights is None:
        return features
    return torch.einsum("lbnd,l->bnd", features, features.new_tensor(layer_weights)).unsqueeze(0)


def _numbers(*values):
    """The numbers of tensors, one after the other; NaN as an empty field."""
    return ["" if v != v else v for value in values for v in value.double().flatten().tolist()]


def _slots(mask):
    return " ".join(map(str, mask.nonzero().flatten().tolist()))


def vertex_rows(out, b):
    """VERTEX_COLUMNS from kind on, of event b's vertices in HybridHeadV2's outputs, the primary ones first."""
    upper, rows = torch.triu_indices(3, 3).unbind(0), []
    for k in out["primary_vertex_valid"][b].nonzero().flatten().tolist():
        fit = _numbers(out["vertex_covariance"][b][upper], out["chi_square"][b]) if k == 0 else [""] * 7
        rows.append(["pileup" if k else "pv", *_numbers(out["primary_vertices"][b, k]), *fit,
                     _slots(out["track_primary_vertex"][b] == k), *[""] * 6])
    for k in out["sv_is_valid"][b].nonzero().flatten().tolist():
        rows.append([KINDS[out["sv_kind"][b, k]], *_numbers(out["sv_estimate"][b, k], out["sv_covariance"][b, k][upper],
                                                           out["sv_chi2"][b, k]), _slots(out["sv_track_mask"][b, k]),
                     *_numbers(*(out[key][b, k] for key in (
                         "sv_probability", "sv_momentum", "sv_displacement", "sv_decay_length_significance")))])
    return rows


def point_rows(out, b, points, target, reg):
    """POINT_COLUMNS from point_idx on, of event b's hits: points (N, 4), target (N,) and reg (N, 8) as in the data."""
    probs = out["mask_probs"][b:b + 1, :len(points)]
    track = assign_points_to_masks(
        {"pred_probs": out["class_probs"][b:b + 1], "pred_masks": probs.permute(0, 2, 1)}, option=2)
    values = torch.cat([points.double(), reg.double()], 1).tolist()
    return [[i, *row, *rest] for i, (row, *rest) in enumerate(zip(
        values, target.tolist(), track["assignments"][0].tolist(), probs[0].double().amax(-1).tolist(), strict=True))]


@torch.no_grad()
def main(args):
    """Runs with make_parser's options; returns the paths of the files written."""
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False         # full fp32
    trained_on = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["settings"]["cache"]
    args.config = args.config or trained_on["config"]
    head = load_hybridheadv2(args.checkpoint, args.detector, {**trained_on, "checkpoint": os.path.basename(
        args.pretrained_ckpt)}, args.device)
    events, model = load_events(args), load_backbone(args)
    loader = DataLoader(events, args.eval_batch_size, num_workers=args.num_workers, collate_fn=collate)
    os.makedirs(args.root_dir, exist_ok=True)
    paths = [os.path.join(args.root_dir, f"{args.config}_eval_hybridheadv2_{name}.csv")
             for name in ("vertices", "per_point_data")[:1 + args.save_csv]]
    if exists := [path for path in paths if os.path.exists(path)]:
        raise FileExistsError(f"{', '.join(exists)}: choose another folder")
    files = [open(path, "x", newline="") for path in paths]
    try:
        vertices, *per_point = (csv.writer(f, lineterminator="\n") for f in files)
        for writer, columns in zip((vertices, *per_point), (VERTEX_COLUMNS, POINT_COLUMNS), strict=False):
            writer.writerow(columns)
        n, n_empty, kinds = 0, 0, dict.fromkeys(("pv", "pileup", *KINDS[2:]), 0)
        for points, mask, targets, reg in tqdm(loader):
            on_device = points.to(args.device)
            features = backbone_features(model, on_device, trained_on["layer_weights"])
            out = head(on_device, features, mask.to(args.device), decays=PAIR_LISTS[args.sv_list])
            out = {key: value.cpu() if torch.is_tensor(value) else value for key, value in out.items()}
            for b in range(len(points)):
                rows = vertex_rows(out, b)
                n_empty += not rows
                for row in rows:
                    kinds[row[0]] += 1
                    vertices.writerow([n, events.idxlist[n], *row])
                for writer in per_point:
                    writer.writerows([n, *row] for row in point_rows(out, b, points[b][mask[b]], targets[b], reg[b]))
                n += 1
    finally:
        for f in files:
            f.close()
    print(f"{n} events, {n_empty} without a vertex: " + ", ".join(f"{number} {kind}" for kind, number in kinds.items()))
    print("\n".join(paths))
    return paths


if __name__ == "__main__":
    main(make_parser().parse_args())
