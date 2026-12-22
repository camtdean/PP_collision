#!/usr/bin/env python3
"""
Store the vertex fit's tracks of some events once (hits -> backbone -> track finder -> ACTS), with their truth and backbone
features, to train and score a TrackScorer on. Run from train/downstream:

    python export_vertex_tracks.py --run_config ../../scripts/configs/vertex_<run>.yaml --split train --first 0 \\
        --events 5000 --out <new folder>

Takes eval_vertex_reconstruction.py's options (and its run file) for the checkpoints, detector and speed. --alter exports the
same events as a different detector would see them. Reading an export: vertexing/trackexport.py's TrackExport.
"""
from eval_vertex_reconstruction import launch, make_parser, parse_args


def main():
    parser = make_parser("Export the vertex fit's tracks")
    parser.add_argument("--split", required=True, choices=["train", "test"], help="data_root's or data_root_test's events")
    parser.add_argument("--first", type=int, default=0, help="First event (of those the dataset keeps)")
    parser.add_argument("--events", type=int, required=True, help="Number of events")
    parser.add_argument("--out", required=True, help="New folder for the export")
    parser.add_argument("--alter", default="none", choices=["none", "beam_shift", "resolution", "drop_hits"],
                        help="Alter the hits before the backbone (variation.py)")
    parser.add_argument("--alter_shift", type=float, default=0.1, help="beam_shift: cm in x")
    parser.add_argument("--alter_resolution", type=float, default=1.5, help="resolution: the hit errors times this")
    parser.add_argument("--alter_drop", type=float, default=0.1, help="drop_hits: share of the hits lost")
    parser.add_argument("--alter_seed", type=int, default=0, help="Seed of the alteration's random numbers")
    parser.set_defaults(no_output=True)         # no run folder: the export is the output
    args = parse_args(parser)
    if args.vertex_method != ["hybrid"] or args.vertex_checkpoint or args.track_scorer or not args.usepretrain:
        parser.error("the export is of the untrained hybrid's tracks, from the backbone's features")
    trainer, checkpoint_path = launch(args)
    trainer.setup_vertexing(checkpoint_path)
    trainer.export_tracks(args.split, args.first, args.events, args.out, args.eval_batch_size, alter=args.alter,
                          alter_seed=args.alter_seed, shift=args.alter_shift, resolution=args.alter_resolution,
                          drop=args.alter_drop)
    trainer.cleanup()


if __name__ == "__main__":
    main()
