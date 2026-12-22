"""
vertex_reconstruction_trainer.py: HybridVertexHead after a trained track-finding head.

    frozen backbone -> frozen track finder -> HybridVertexHead (PV + SVs)

Entry points: inference() (eval_vertex_reconstruction.py), export_tracks() (export_vertex_tracks.py: the vertex fit's
tracks, for the training of a TrackScorer), train(). Truth is used only for scoring and training. Per-point CSV: track finding's columns (vtx_*: truth production vertex), reco_vtx_* (reconstructed PV)
and test_* truth columns.
"""

import copy
import gc
import inspect
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.init as init
from cosine_annealing_warmup import (
    CosineAnnealingWarmupRestarts,  # pip install 'git+https://github.com/katsura-jp/pytorch-cosine-annealing-with-warmup'
)
from torch.nn.parallel import DistributedDataParallel
from tqdm import tqdm

sys.path.append('../..')

import csv

import vertexing
from downstream_util import get_vertex_label
from loss import (
    VertexHungarianMatcher,
    assign_points_to_masks,
    compute_vertex_metrics,
    compute_vertex_set_loss,
    vertex_reg_loss,
)
from trackinghead import MambaAttentionHead
from vertexing import HybridVertexHead
from vertexing.purevertexhead import PureVertexHead, PureVertexing
from vertexing.scores import concat_records, event_record, summary
from vertexing.trackexport import DATA_SETTINGS, TrackExportWriter, check_fingerprint, make_fingerprint
from vertexing.variation import alter_hits, alteration

from fm4npp.datasets.dataset import get_data_loader
from fm4npp.models.linformer_gpt import LinformerGPT
from fm4npp.models.longformer_gpt import LongformerGPT
from fm4npp.models.mambagpt import Mamba1GPT, MambaGPT
from fm4npp.utils import count_parameters

PAD_VALUE = -100

# track finding's per-point CSV columns (batch_idx: the event's index; vtx_*: the hit's particle's truth production
# vertex, cm)
PER_POINT_COLUMNS = ("batch_idx", "point_idx", "E_norm", "eta_norm", "phi_norm", "r_norm",
                     "px", "py", "pz", "vtx_x", "vtx_y", "vtx_z", "charge", "energy",
                     "seg_target", "pred_assignment", "confidence")

# the reconstructed PV, cm
RECO_COLUMNS = ("reco_vtx_x", "reco_vtx_y", "reco_vtx_z")

# TESTING ONLY: the truth PV (get_vertex_label) and reconstructed - truth, cm, NaN where undefined; the rank of
# the hit's particle's primary vertex (0: the PV, 1, 2...: pileup; -1: none)
TEST_COLUMNS = ("test_truth_vtx_x", "test_truth_vtx_y", "test_truth_vtx_z",
                "test_residual_x", "test_residual_y", "test_residual_z", "test_residual_3d", "test_truth_pv_index")

CSV_COLUMNS = PER_POINT_COLUMNS + RECO_COLUMNS + TEST_COLUMNS


def write_metrics_log(metrics, logfile):
    """
    Append metrics to logfile as track_finding_trainer.inference() writes them: a tab-separated header line,
    then the values.
    """
    with open(logfile, "a") as f:
        f.write("\t".join(metrics) + "\n")
        f.write("\t".join(str(v) for v in metrics.values()) + "\n")


def residual_table(results):
    """
    Display only (params.residual_table): per vertex_method the 3D PV residual (cm) median, 68% and 90% over its
    events with a reconstructed and a truth PV. results: run_vertexing's dict. Returns the lines.
    """
    lines = [f"{'PV residual (cm)':18s}{'events':>8s}{'median':>10s}{'68%':>10s}{'90%':>10s}"]
    for method, r in results.items():
        residual = (r["vertex_estimate"] - r["vertex_target"])[r["fit_is_valid"]].double().norm(dim=-1)
        lines.append(f"{method:18s}{len(residual):8d}" + "".join(
            f"{v:10.4f}" for v in (torch.quantile(residual, residual.new_tensor([0.5, 0.68, 0.9])).tolist()
                                   if len(residual) else [float("nan")] * 3)))
    return lines


def write_per_point_csv(columns, path):
    """
    Write {column: 1-D array} as pandas' to_csv(index=False) would (round-trip floats, NaN as
    empty), without pandas.
    """
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator=os.linesep)
        writer.writerow(columns)
        for row in zip(*(c.tolist() for c in columns.values()), strict=True):
            writer.writerow(["" if v != v else v for v in row])    # v != v only for NaN


def per_point_columns(first_event, grouped, label, reg, mask, class_probs, mask_probs, vertex, truth_vertex,
                      hit_vertex):
    """
    One batch of the per-point CSV.

    Args:
        first_event: index of the batch's first event (batch_idx = first_event + its row); grouped: (B, N, 4); label: (B, N) truth track ID; reg: (B, N, 8) truth;
        mask: (B, N) real hits; class_probs, mask_probs: raw track-head outputs; vertex: (B, 3) reconstructed PV;
        truth_vertex: (B, 3), NaN where undefined; hit_vertex: (B, N) the hit's primary-vertex rank (get_vertex_label).

    Returns:
        dict column -> 1-D array (CSV_COLUMNS), one entry per real hit.
    """
    assign = assign_points_to_masks({"pred_probs": class_probs, "pred_masks": mask_probs.permute(0, 2, 1)},
                                    option=2)["assignments"]
    b, n = mask.nonzero(as_tuple=True)

    def col(t):
        # float64 (exact for float32) so the CSV prints each value as track_finding_trainer.inference()'s .item() does
        t = t[b, n] if t.dim() == 2 else t[b]
        return t.double().cpu().numpy()

    columns = {
        "batch_idx": (first_event + b).cpu().numpy(),
        "point_idx": n.cpu().numpy(),
        **{name: col(grouped[..., k]) for k, name in enumerate(("E_norm", "eta_norm", "phi_norm", "r_norm"))},
        **{name: col(reg[..., k]) for k, name in enumerate(("px", "py", "pz"))},
        **{name: col(reg[..., k]) for k, name in zip((3, 4, 5), ("vtx_x", "vtx_y", "vtx_z"), strict=True)},
        **{name: col(vertex[:, k]) for k, name in enumerate(RECO_COLUMNS)},
        "charge": col(reg[..., 6]), "energy": col(reg[..., 7]),
        "seg_target": label.to(mask.device)[b, n].cpu().numpy(),
        "pred_assignment": assign[b, n].cpu().numpy(),
        "confidence": col(mask_probs.max(dim=-1).values),
    }
    # TESTING ONLY
    residual = vertex.double() - truth_vertex.double()
    for k, axis in enumerate("xyz"):
        columns[f"test_truth_vtx_{axis}"] = col(truth_vertex[:, k])
        columns[f"test_residual_{axis}"] = col(residual[:, k])
    columns["test_residual_3d"] = col(residual.norm(dim=-1))
    columns["test_truth_pv_index"] = hit_vertex.to(mask.device)[b, n].cpu().numpy()
    return {k: columns[k] for k in CSV_COLUMNS}


class DownstreamTrainer():

    # ------------------------------------------------------------------------------------------
    # Infrastructure as in the other downstream trainers (track_finding_trainer, point_classification_trainer)
    # ------------------------------------------------------------------------------------------

    def __init__(self, params, args):
        
        ''' init vars for distributed training (ddp) and logging'''
        self.root_dir = args.root_dir
        self.config = args.config 
        self.run_num = args.run_num
        self.world_size = 1
        
        if 'WORLD_SIZE' in os.environ:
            self.world_size = int(os.environ['WORLD_SIZE'])

        self.local_rank = 0
        self.world_rank = 0
        
        if self.world_size > 1: # multigpu, use DDP with standard NCCL backend for communication routines
            dist.init_process_group(backend='nccl',
                                    init_method='env://')
            self.world_rank = dist.get_rank()
            self.local_rank = int(os.environ["LOCAL_RANK"])

        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            torch.backends.cudnn.benchmark = True

        self.log_to_screen = (self.world_rank==0)
        self.device = torch.cuda.current_device() if torch.cuda.is_available() else torch.device('cpu')
        
        self.params = params
        self.use_amp = bool(getattr(self.params, 'use_amp', True))
        # how vertices are found: hybrid (HybridVertexHead), pure (PureVertexing); the eval runs each of
        # vertex_methods, training the first
        methods = getattr(self.params, "vertex_method", None) or "hybrid"
        self.vertex_methods = [methods] if isinstance(methods, str) else list(methods)
        self.vertex_method = self.vertex_methods[0]
        print("running on rank {} with world size {}".format(self.world_rank, self.world_size))



        
    def init_exp_dir(self, exp_dir):
        """
        Run folder exp_dir with a new logs/<name>_<N>.log (parameters, then metrics; name: params.run_name, default
        vertex_eval); its per-point CSV goes to data/ (csv_path), its metrics JSON to metrics/ (metrics_path). No
        files with no_output.
        """
        self.params['experiment_dir'] = os.path.abspath(exp_dir)
        if getattr(self.params, "no_output", False):
            self.logfile = self.csv_path = self.metrics_path = os.devnull
            return
        logs, idx = os.path.join(exp_dir, "logs"), 0
        name = getattr(self.params, "run_name", None) or "vertex_eval"
        if self.world_rank == 0:
            os.makedirs(logs, exist_ok=True)
            os.makedirs(os.path.join(exp_dir, "data"), exist_ok=True)
            os.makedirs(os.path.join(exp_dir, "metrics"), exist_ok=True)
            while os.path.exists(os.path.join(logs, f'{name}_{idx}.log')):
                idx += 1
        self.logfile = os.path.join(logs, f'{name}_{idx}.log')
        self.csv_path = os.path.join(exp_dir, "data", f'{name}_{idx}_per_point_data.csv')
        self.metrics_path = os.path.join(exp_dir, "metrics", f'{name}_{idx}.json')
        if self.world_rank == 0:
            with open(self.logfile, 'w') as f:
                f.write('Initialized at: {}\n'.format(time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(time.time()))))
        if dist.is_initialized():
            dist.barrier()

    def log_infile(self, log):
        with open(self.logfile, "a") as f:
            f.write("{}\n".format(log))

    def parse_exp_details(self, D):
        """The run's parameters, one per line, for the run log."""
        return 'Important Details:\n' + ''.join(f'{a}: {b}\n' for a, b in D.items())

    def launch(self, train=True):
        """Run folder, backbone (pretrained checkpoint), optimizer and loaders; train=False (the eval): the test
        loader only."""
        # the run folder: params.run_folder (the eval: <backbone>/<track head>), else <config>/<run_num>
        exp_dir = os.path.join(self.root_dir, getattr(self.params, "run_folder", None) or os.path.join(self.config, self.run_num))
        self.init_exp_dir(exp_dir)

        self.params['global_batch_size'] = self.params.batch_size
        self.params['local_batch_size'] = int(self.params.batch_size//self.world_size)
        self.params['global_valid_batch_size'] = self.params.valid_batch_size
        self.params['local_valid_batch_size'] = int(self.params.valid_batch_size//self.world_size)

        print('batch size: ', self.params['global_batch_size'])
        print('local batch size: ', self.params['local_batch_size'])

        self.log_infile(self.parse_exp_details(self.params.params))       

        # get the pretrained model
        self.klen = self.params.klen
        if self.params.mambaversion == 'mamba1':
            self.model = Mamba1GPT(embed_dim=self.params.embed_dim, num_layers=self.params.num_layers_backbone,
                                d_state=self.params.d_state, d_conv=4, expand=2, klen=self.klen, dropout=self.params.dropout,
                                embed_method=self.params.embed_method, pe_method=self.params.pe_method)
        elif self.params.mambaversion == 'longformer':
            self.model = LongformerGPT(
                embed_dim=self.params.embed_dim,
                num_layers=self.params.num_layers_backbone,
                num_heads=self.params.num_heads_backbone,
                window_size=getattr(self.params, 'window_size', 256),
                mlp_ratio=getattr(self.params, 'mlp_ratio', 2.0),
                klen=self.klen,
                dropout=self.params.dropout,
                embed_method=self.params.embed_method,
                pe_method=self.params.pe_method
            )
        elif self.params.mambaversion == 'linformer':
            self.model = LinformerGPT(
                embed_dim=self.params.embed_dim,
                num_layers=self.params.num_layers_backbone,
                num_heads=self.params.num_heads_backbone,
                seq_len=getattr(self.params, 'seq_len', 512),
                proj_dim=getattr(self.params, 'proj_dim', 256),
                mlp_ratio=getattr(self.params, 'mlp_ratio', 2.0),
                klen=self.klen,
                dropout=self.params.dropout,
                embed_method=self.params.embed_method,
                pe_method=self.params.pe_method
            )
        else:
            self.model = MambaGPT(embed_dim=self.params.embed_dim, num_layers=self.params.num_layers_backbone,
                    d_state=self.params.d_state, d_conv=4, expand=2, klen=self.klen, dropout=self.params.dropout,
                    embed_method=self.params.embed_method, pe_method=self.params.pe_method)
        



        def initialize_mamba2(model, d_state, embed_dim):
            """ Properly initializes Mamba v2 to ensure stable learning. """
            
            with torch.no_grad():
                for name, param in model.named_parameters():

                    if "lin_B" in name:
                        param.normal_(mean=0.0, std=(d_state / embed_dim)**0.5)

                    elif "lin_C" in name:
                        param.normal_(mean=0.0, std=(1.0 / (embed_dim*d_state))**0.5)

                    elif "norm.weight" in name:
                        init.ones_(param)

                    # Bias Terms
                    elif "bias" in name:
                        init.zeros_(param)

                print("✅ Mamba v2 Model Initialized")
                
        Nu = self.params.embed_dim
        Nx = getattr(self.params, 'd_state', 16)

        # Only initialize Mamba models with Mamba-specific initialization
        if self.params.mambaversion in ['mamba1', 'mamba2']:
            initialize_mamba2(self.model, Nx, Nu)
        else:
            if self.world_rank == 0:
                print(f"✅ {self.params.mambaversion.capitalize()} Model Initialized")

        self.model = self.model.to(self.device)
        if self.world_rank == 0:
            print('Nparams: ', count_parameters(self.model))

        # distributed wrapper for data parallel
        if dist.is_initialized():
            self.model = DistributedDataParallel(self.model,
                                                device_ids=[self.local_rank],
                                                output_device=[self.local_rank],
                                                find_unused_parameters=True)

            

        # set an optimizer and learning rate scheduler   
        params_a   = []
        params_b   = []
        params_c   = []
        params_else= []

        for name, p in self.model.named_parameters():
            if "A_log" in name:
                params_a.append(p)   # might do LR ~ Nu
            elif "lin_B" in name:
                params_b.append(p)   # might do LR ~ Nx / sqrt(Nu)
            elif "lin_C" in name:
                params_c.append(p)   # might do LR ~ sqrt(Nu) / Nx
            else:
                params_else.append(p)
                
        self.optimizer = torch.optim.AdamW([
            {"params": params_a,   "lr": self.params.min_lr * Nu},                   # e.g. for A
            {"params": params_b,   "lr": self.params.min_lr * Nx / (Nu**0.5)},       # e.g. for B
            {"params": params_c,   "lr": self.params.min_lr * (Nu**0.5) / Nx},       # e.g. for C
            {"params": params_else,"lr": self.params.min_lr},
        ], weight_decay=0.1, betas=(0.9, 0.95))

        self.scaler = torch.amp.GradScaler('cuda', enabled=self.use_amp)
        self.scheduler = CosineAnnealingWarmupRestarts(self.optimizer,
                                          first_cycle_steps=getattr(self.params, 'total_steps', 200),
                                          max_lr=self.params.max_lr,
                                          min_lr=self.params.min_lr,
                                          warmup_steps=self.params.warmup_steps)

        
        # get the dataloaders
        if not train:
            # the eval: the test loader. get_data_loader (shared) builds the training set too; limited to its first
            # event it is not scanned (all its events otherwise)
            loader_params = copy.copy(self.params)
            loader_params.limit_data, loader_params.limit_size = True, 1
            self.train_data_loader = self.train_sampler = None
            _, _, self.val_data_loader, _ = get_data_loader(loader_params, dist.is_initialized())
        else:
            self.train_data_loader, self.train_sampler, self.val_data_loader, _ = get_data_loader(self.params,
                                                                                                  dist.is_initialized())

        # checkpointing
        self.iters = 0
        self.startEpoch = 0
        self.resumed = False

        ##### Pretraining checkpoint
        print("Loading checkpoint %s"%self.params.pretrained_ckpt)
        self.restore_checkpoint(self.params.pretrained_ckpt)
        self.resumed = True

        self.startEpoch = 0
        self.epoch = self.startEpoch
        self.logs = {}

        # 
        #  training


    def cleanup(self):
        # 1) break references to big objects
        for obj in ("model", "down_model", "vertex_head", "pure_vertex",
                    "optimizer", "scheduler", "train_state",
                    "train_data_loader", "val_data_loader"):
            if hasattr(self, obj):
                delattr(self, obj)

        # 2) empty CUDA cache and run GC
        torch.cuda.empty_cache()
        gc.collect()

        # 3) tear down DDP if we set it up
        if dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        print("Cleanup complete. All resources released.")

    def _trained_head(self, method=None):
        """The module a method's (default vertex_method) checkpoint holds: PureVertexHead for pure, else
        HybridVertexHead."""
        head = self.pure_vertex.head if (method or self.vertex_method) == "pure" else self.vertex_head
        return getattr(head, "module", head)          # DDP-wrapped or not

    def _save_checkpoint(self, filename, epoch, is_best, loss, method=None):
        """The method's (default vertex_method) trained head's weights (_trained_head; the backbone and track head
        stay frozen) and, in training, its optimizer, scheduler, bests and early-stopping count (train_state), with
        vertex_method and the run's params, to params.checkpoint_dir/filename."""
        method = method or self.vertex_method
        state = getattr(self, "train_state", {}).get(method, {})
        checkpoint = {"epoch": epoch, "model_state_dict": self._trained_head(method).state_dict(),
                      "best_loss": state.get("best_loss"), "best_pv": state.get("best_pv"),
                      "stagnation": state.get("stagnation", 0), "anneal_step": state.get("anneal_step"),
                      "anneal_from": state.get("anneal_from"), "stopped": state.get("stopped", False),
                      "current_loss": loss, "is_best": is_best,
                      "vertex_method": method, "params": vars(self.params)}
        for key in ("optimizer", "scheduler"):
            if key in state:
                checkpoint[key + "_state_dict"] = state[key].state_dict()
        torch.save(checkpoint, os.path.join(self.params.checkpoint_dir, filename))

    def load_checkpoint(self, checkpoint_path, inference=False, method=None):
        """The trained head's weights (_trained_head(method)) from a _save_checkpoint file (strict: its settings and
        vertex_method must match method, default this run's); without inference (training: train_state[method]) also
        its optimizer and scheduler, the next epoch, the best loss and PV residual median and the early-stopping
        count."""
        method = method or self.vertex_method
        checkpoint, weights = self._load_checkpoint_state(checkpoint_path, "model_state_dict")
        if checkpoint.get("vertex_method", "hybrid") != method:
            raise ValueError(f"{checkpoint_path} is a vertex_method {checkpoint.get('vertex_method', 'hybrid')!r} "
                             f"checkpoint; wanted {method!r}")
        self._trained_head(method).load_state_dict(weights)
        if not inference:
            state = self.train_state[method]
            for key in ("optimizer", "scheduler"):
                if key + "_state_dict" in checkpoint:
                    state[key].load_state_dict(checkpoint[key + "_state_dict"])
            # anneal_step, anneal_from, stopped: absent from checkpoints older than the anneal (2026-12-08); such a
            # checkpoint resumes as not stopped and, with its stagnation at patience, starts annealing after one epoch
            state.update(epoch=checkpoint.get("epoch", 0) + 1, stagnation=checkpoint.get("stagnation", 0),
                         best_loss=float("inf") if checkpoint.get("best_loss") is None else checkpoint["best_loss"],
                         best_pv=float("inf") if checkpoint.get("best_pv") is None else checkpoint["best_pv"],
                         anneal_step=checkpoint.get("anneal_step"), anneal_from=checkpoint.get("anneal_from"),
                         stopped=checkpoint.get("stopped", False))
        if self.log_to_screen:
            print(f"Loaded {method} checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")

    @staticmethod
    def _load_checkpoint_state(path, key):
        """A checkpoint (on the CPU) and its key's state dict without DDP's "module." prefixes."""
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        return checkpoint, {k.replace("module.", ""): v for k, v in checkpoint[key].items()}

    def restore_checkpoint(self, checkpoint_path):
        checkpoint, state = self._load_checkpoint_state(checkpoint_path, "model_state")
        self.model.load_state_dict(state)

        self.iters = checkpoint['iters']
        if self.train_data_loader is not None:     # the eval builds no train loader
            self.startEpoch = checkpoint['epoch']+1 if self.iters % len(self.train_data_loader) == 0 else checkpoint['epoch']
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

    # ------------------------------------------------------------------------------------------
    # Training: PureVertexHead (vertex_method pure) and HybridVertexHead's learnable parts (hybrid), together or
    # alone, with the backbone and track head frozen; same names and signatures as the other trainers.
    # ------------------------------------------------------------------------------------------

    # the terms of the training loss and their weights (params: pure_vertex_<term>_weight)
    PURE_LOSS_WEIGHTS = {"loss_matched_ce": 0.5, "loss_unmatched_ce": 0.1, "loss_dice": 1.0, "loss_focal": 30.0,
                            "loss_position": 1.0, "loss_position_l1": 1.0, "loss_vote": 1.0}
    PURE_POSITION_BETA = 0.5    # compute_vertex_set_loss's position_beta; setting pure_vertex_position_beta
    # lowest validation PV rate at which an epoch can be the best-PV checkpoint; settings <prefix>min_pv_rate
    MIN_PV_RATE = {"pure": 0.9, "hybrid": 0.85}
    # what a method's early stopping and <name>_checkpoint.pth select on (setting <prefix>select_on): 'loss' (the
    # validation loss) or 'pv' (the validation PV median at a PV rate of at least min_pv_rate). hybrid: 'pv', as its
    # training loss cannot see missed PVs while its validation loss is dominated by their penalty.
    SELECT_ON = {"pure": "loss", "hybrid": "pv"}
    # cm: hybrid's validation loss of an event with a true PV and no fitted one (the per-coordinate L1 of a
    # no-information guess); setting vertex_train_missed_pv_penalty_cm
    HYBRID_MISSED_PV_PENALTY_CM = 1.8

    def setup_pure_vertexing(self, saved=None):
        """
        Build PureVertexing (after launch()). From params: any PureVertexHead or PureVertexing argument as
        pure_vertex_<argument> (e.g. pure_vertex_n_vertex_slots, pure_vertex_min_sigma_z), each only where
        set; pe_method; the track slots: max_gt_classes.

        Args:
            saved: a checkpoint's params (the eval): its pure_vertex_<argument> where this run sets none.
        """
        value = lambda name: (lambda v: (saved or {}).get("pure_vertex_" + name) if v is None else v)(  # noqa: E731
            getattr(self.params, "pure_vertex_" + name, None))
        settings = lambda cls: {name: value(name) for name in inspect.signature(cls.__init__).parameters  # noqa: E731
                                if value(name) is not None}
        head = PureVertexHead(**{
            "input_dim": self.params.embed_dim, "pe_method": getattr(self.params, "pe_method", "nerf"),
            "num_feature_layers": 1 if getattr(self, "pure_combine_weights", None) is not None
            else self.params.num_layers_backbone,
            **settings(PureVertexHead)})
        self.pure_vertex = PureVertexing(
            head, **{"n_track_slots": self.params.max_gt_classes, **settings(PureVertexing)}).to(self.device)

    def _beam_position(self):
        """The beam line (x, y) cm of the truth labels: HybridVertexHead's when built, else params.vertex_beam_position,
        the detector file's (vertex_detector) beam_position_cm, Detector's default."""
        if hasattr(self, "vertex_head"):
            return self.vertex_head.tracks.detector.beam_position
        beam = getattr(self.params, "vertex_beam_position", None)
        if beam is None and getattr(self.params, "vertex_detector", None):
            import yaml
            with open(self.params.vertex_detector) as f:
                beam = yaml.safe_load(f).get("beam_position_cm")
        return tuple(beam or inspect.signature(vertexing.detector.Detector.__init__).parameters["beam_position"].default)

    def _truth_labels(self, reg, label, mask):
        """get_vertex_label over the hits whose particle starts within params.truth_radius of the beam line (padded
        rows excluded: their zeros would pass); the truth PV: the origin shared by the most particles."""
        beam = self._beam_position()
        return get_vertex_label(reg, particle_id=label, valid_tracks=(torch.hypot(
            reg[..., 3] - beam[0], reg[..., 4] - beam[1]) < self.params.truth_radius) & mask)

    def _cached_loader(self, cache_dir, live, batch_size, shuffle):
        """
        A loader of (points, label, features, reg) from a track-finding feature cache (scripts/cache_features.py)
        and the live dataset's reg (CachedVertexDataset). The cache must be this backbone's. A layer-combined cache
        sets pure_combine_weights (params pure_vertex_combine_weights): the head then takes one feature
        layer and live features are combined the same way.
        """
        from vertex_cached_dataset import CachedVertexCollator, CachedVertexDataset
        dataset = CachedVertexDataset(cache_dir, live)
        cache = dataset.cache
        if cache.meta["checkpoint"] != os.path.basename(self.params.pretrained_ckpt) or cache.embed_dim != self.params.embed_dim:
            raise ValueError(f"{cache_dir} holds the features of {cache.meta['checkpoint']} (width {cache.embed_dim}), "
                             f"not of {self.params.pretrained_ckpt} (width {self.params.embed_dim})")
        weights = cache.layer_weights if cache.combine_layers else None
        if cache.combine_layers and weights is None:
            raise ValueError(f"{cache_dir} stores one layer without layer_weights: live features cannot match it")
        if getattr(self, "pure_combine_weights", weights) != weights:
            raise ValueError("the training and validation caches combine the layers differently")
        self.pure_combine_weights = weights
        if weights is not None:
            self.params["pure_vertex_combine_weights"] = weights
        return torch.utils.data.DataLoader(dataset, batch_size=int(batch_size), shuffle=shuffle,
                                           num_workers=self.params.num_data_workers,
                                           collate_fn=CachedVertexCollator())

    def _batch_losses(self, batch, methods, aux=True, cached=False):
        """
        One loader batch (grouped, label, knearest, reg; with cached a _cached_loader batch: its features instead
        of the backbone's) through the frozen backbone, once, and each of methods' heads.

        Returns {method: (loss, terms, residual, n_true)}: the loss, its terms as floats, the PV residual (cm) of
        the events with a reconstructed and a truth PV, and the number of events with a truth PV.
            pure: PURE_LOSS_WEIGHTS over compute_vertex_set_loss's terms (with aux the same on each of the
                head's aux outputs added; terms: the final output's); the truth PV: a primary vertex (no fallback).
            hybrid: the frozen track head, then HybridVertexHead; vertex_reg_loss (L1, cm) of the PV over those events
                (terms: loss_l1); without one the loss carries no gradient.
        """
        if len(batch) != 4:
            raise RuntimeError("loader must yield (grouped, label, knearest, reg): the test set with "
                               "params.return_reg_test = True before launch(), a training set with its "
                               "dataset's return_reg = True")
        grouped, label, third, reg = (t.to(self.device) if torch.is_tensor(t) and (cached or k != 2) else t
                                      for k, t in enumerate(batch))
        grouped = grouped.reshape(grouped.size(0), -1, grouped.size(-1))
        mask = grouped[..., 0] != PAD_VALUE
        with torch.no_grad():
            pre_embed = None if cached else self.model(grouped, return_z=True)[1]
            truth = self._truth_labels(reg, label, mask)
        results, n_true = {}, int(truth["vertex_valid"].sum())
        if "pure" in methods:
            outputs, raw = self.pure_vertex(grouped, third.float() if cached else self._pure_features(pre_embed),
                                               mask)
            targets = [{"labels": torch.ones(n, dtype=torch.long, device=self.device),
                        "masks": (hit_vertex == torch.arange(n, device=self.device).unsqueeze(-1)).float(),
                        "positions": vertices[:n].float()}
                       for n, hit_vertex, vertices in zip(truth["n_primary_vertices"].tolist(), truth["hit_vertex"],
                                                          truth["primary_vertices"], strict=True)]
            loss, terms = 0.0, None
            for out in [raw] + (raw["aux_list"] if aux else []):
                losses = compute_vertex_set_loss(
                    {"pred_probs": out["vertex_class_probs"], "pred_masks": out["vertex_mask_probs"].permute(0, 2, 1),
                     "pred_positions": out["vertex_position"], "pred_log_variance": out["vertex_log_variance"],
                     # the votes (position_mode 'vote'): in the final output only
                     **({"vote_positions": out["vote_position"], "vote_log_variance": out["vote_log_variance"]}
                        if "vote_position" in out else {})},
                    targets, mask, self.matcher, position_beta=self.position_beta)
                loss = loss + sum(weight * losses[term] for term, weight in self.loss_weights.items())
                terms = terms or {term: losses[term].item() for term in self.loss_weights}
            # scored on the events with a primary vertex (the head's targets; no fallback PV)
            has_pv = truth["n_primary_vertices"] > 0
            ok = outputs["fit_is_valid"] & has_pv
            results["pure"] = (loss, terms,
                                  (outputs["vertex_estimate"] - truth["vertex_target"])[ok].norm(dim=-1).detach().cpu(),
                                  int(has_pv.sum()))
        if "hybrid" in methods:
            with torch.no_grad():
                out = self.down_model(grouped, self._layer_features(pre_embed), pretrain=True, padding_mask=mask)
            vertex, valid, _ = self._vertex_head_chunk([{"mask": mask, "grouped": grouped,
                                                         "class_probs": out["class_probs"],
                                                         "mask_probs": out["mask_probs"]}])[0][0]
            ok, target = valid & truth["vertex_valid"].cpu(), truth["vertex_target"].cpu().to(vertex.dtype)
            loss = vertex_reg_loss(vertex, target, ok)["loss"]
            results["hybrid"] = (loss, {"loss_l1": loss.item()}, (vertex - target)[ok].norm(dim=-1).detach(), n_true)
        return results

    def train(self, pretrain=True, train_from_checkpoint=False, checkpoint_path=None):
        """
        Train each of vertex_methods' heads in one run on the frozen backbone's features (computed once per batch),
        in fp32, each with its own optimizer, schedule, log and checkpoints.
            pure: PureVertexHead; settings pure_vertex_<name> (the head's arguments, <term>_weight for
                PURE_LOSS_WEIGHTS, position_beta, cost_position_weight).
            hybrid: HybridVertexHead's learnable parts (built with learn_weights: the track weight network, the soft pT and
                beam-line gates, the Kalman fallback's covariance scale) after the frozen track head
                (params.track_checkpoint); settings vertex_train_<name>. Its other settings as in the eval
                (setup_vertexing).
        Per method: AdamW (<prefix>max_lr, default max_lr; weight decay 1e-4), gradient norm clipped to 1 (a step
        with a non-finite gradient is skipped and counted), cosine schedule with warmup stepped per epoch
        (first_cycle_steps, default max_epochs; <prefix>min_lr, default min_lr; warmup_steps). Each epoch: the
        training set, then the validation set (its first pure_vertex_val_events events, default all; the
        training set with pure_vertex_val_on_train).

        With params.feature_cache / feature_cache_val (the track finder's caches, _cached_loader; pure only)
        the training / validation features are read instead of computed.

        Writes to params.checkpoint_dir, per method (<name>: log_file_name with {method} filled in, without its
        extension): the log (per epoch the losses, the PV residual medians, the validation loss terms),
        <name>_checkpoint.pth at the best of the selection metric (<prefix>select_on, default SELECT_ON: pure the
        validation loss, hybrid the PV median), <name>_best_pv_checkpoint.pth at the best validation PV
        residual median among the epochs with a validation PV rate of at least <prefix>min_pv_rate (default
        MIN_PV_RATE) and <name>_last_checkpoint.pth after every epoch. After <prefix>patience epochs (default 15)
        without a better selection metric (by <prefix>min_delta, default 1e-4), counted once past
        <prefix>early_stop_warmup epochs (default 60), a method's learning rate is annealed from where the cosine
        left it to its min_lr over <prefix>anneal_epochs epochs (default 20; 0: stop at once), and the method stops
        after them (_end_of_epoch); the others go on. Hybrid's logged training loss is, as its validation loss, per
        event with a true PV, with the missed-PV penalty; its gradient is the mean L1 over the fitted events.

        Args:
            pretrain: backbone features (must be True).
            train_from_checkpoint, checkpoint_path: resume each method (weights, optimizer, schedule, epoch, bests;
                its log is appended to) from checkpoint_path (one method only), default its <name>_last_checkpoint.pth.
        """
        methods = self.vertex_methods
        if self.world_size > 1:
            raise RuntimeError("the vertex training runs in one process: run it with python, not torchrun")
        if not pretrain:
            raise NotImplementedError("the vertex training needs the backbone features (pretrain=True)")
        cache, cache_val = (getattr(self.params, key, None) for key in ("feature_cache", "feature_cache_val"))
        if "hybrid" in methods and (cache or cache_val):
            raise ValueError("vertex_method hybrid trains on the live backbone (its track head takes the backbone's "
                             "features): no feature cache")
        names = {m: self.params.log_file_name.format(method=m) for m in methods}
        stems = {m: name.split('.')[0] for m, name in names.items()}
        if len(set(stems.values())) < len(methods):
            raise ValueError("log_file_name needs a {method} placeholder to train several methods")
        if checkpoint_path and len(methods) > 1:
            raise ValueError("a resume checkpoint path is one method's: none resumes each from its last checkpoint")
        resume = {m: checkpoint_path or os.path.join(self.params.checkpoint_dir, stems[m] + "_last_checkpoint.pth")
                  for m in methods} if train_from_checkpoint else {}
        prefix = {"pure": "pure_vertex_", "hybrid": "vertex_train_"}
        get = lambda m, name, default: (lambda v: default if v is None else v)(  # noqa: E731
            getattr(self.params, prefix[m] + name, None))
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False     # full fp32
        self.train_data_loader.dataset.return_reg = True        # the training set yields reg too
        self.train_cached = self.val_cached = False
        if cache:
            n_live = len(self.train_data_loader.dataset)
            self.train_cached, self.train_data_loader = True, self._cached_loader(
                cache, self.train_data_loader.dataset, self.params.local_batch_size, shuffle=True)
            if len(self.train_data_loader.dataset) < n_live:
                raise ValueError(f"{cache} holds {len(self.train_data_loader.dataset)} events, fewer than the "
                                 f"{n_live} training events asked for: lower --eventnumber")
        if cache_val:
            self.val_cached, self.val_data_loader = True, self._cached_loader(
                cache_val, self.val_data_loader.dataset, self.params.local_valid_batch_size, shuffle=False)
        if getattr(self.params, "pure_vertex_val_on_train", False):
            self.val_cached, self.val_data_loader = self.train_cached, self.train_data_loader

        heads, terms = {}, {}
        if "pure" in methods:
            # resuming: the checkpoint's head settings where this run sets none
            self.setup_pure_vertexing(torch.load(resume["pure"], map_location="cpu", weights_only=False).get(
                "params") if train_from_checkpoint else None)
            heads["pure"] = self.pure_vertex.head
            self.loss_weights = {term: get("pure", term + "_weight", weight)
                                 for term, weight in self.PURE_LOSS_WEIGHTS.items()}
            self.position_beta = get("pure", "position_beta", self.PURE_POSITION_BETA)
            self.matcher = VertexHungarianMatcher(
                cost_class=self.loss_weights["loss_matched_ce"], cost_dice=self.loss_weights["loss_dice"],
                cost_focal=self.loss_weights["loss_focal"], cost_position=get("pure", "cost_position_weight", 1.0),
                position_scale=heads["pure"].position_scale.tolist()).to(self.device)
            terms["pure"] = list(self.loss_weights)
        if "hybrid" in methods:
            self.params["vertex_learn_weights"] = True
            self.setup_vertexing(self.params.track_checkpoint)
            heads["hybrid"], terms["hybrid"] = self.vertex_head, ["loss_l1"]
        self.train_state = {}
        for m, head in heads.items():
            parameters = [p for p in head.parameters() if p.requires_grad]
            print(f"Trainable parameters ({m}): {sum(p.numel() for p in parameters)}")
            max_lr, min_lr = get(m, "max_lr", self.params.max_lr), get(m, "min_lr", self.params.min_lr)
            optimizer = torch.optim.AdamW(parameters, lr=max_lr, weight_decay=0.0001)
            self.train_state[m] = {
                "parameters": parameters, "optimizer": optimizer, "scheduler": CosineAnnealingWarmupRestarts(
                    optimizer, max_lr=max_lr, min_lr=min_lr, warmup_steps=self.params.warmup_steps,
                    first_cycle_steps=int(getattr(self.params, "first_cycle_steps", None) or self.params.max_epochs)),
                "epoch": 0, "best_loss": float("inf"), "best_pv": float("inf"), "stagnation": 0,
                "anneal_step": None, "anneal_from": None, "stopped": False,
                "settings": {"select_on": get(m, "select_on", self.SELECT_ON[m]), "patience": get(m, "patience", 15),
                             "min_delta": get(m, "min_delta", 1e-4),
                             "early_stop_warmup": get(m, "early_stop_warmup", 60),
                             "anneal_epochs": get(m, "anneal_epochs", 20), "min_lr": min_lr,
                             "min_pv_rate": get(m, "min_pv_rate", self.MIN_PV_RATE[m])}}
            if self.train_state[m]["settings"]["select_on"] not in ("loss", "pv"):
                raise ValueError(f"{prefix[m]}select_on must be 'loss' or 'pv'")
            if train_from_checkpoint:
                self.load_checkpoint(resume[m], inference=False, method=m)

        os.makedirs(self.params.checkpoint_dir, exist_ok=True)
        log_paths = {m: os.path.join(self.params.checkpoint_dir, names[m]) for m in methods}
        if not train_from_checkpoint:
            for m in methods:
                with open(log_paths[m], "w") as f:
                    f.write("\t".join(["Epoch", "Train_Loss", "Val_Loss", "Train_PV_median_cm", "Val_PV_median_cm",
                                       "Val_PV_rate"] + terms[m] + ["Skipped_steps", "Time"]) + "\n")
        running = [m for m in methods if not self.train_state[m]["stopped"]]
        for epoch in range(min((self.train_state[m]["epoch"] for m in running), default=0), self.params.max_epochs):
            # a method resumed from a later epoch waits for it; a stopped one is done
            self.active_methods = [m for m in methods if not self.train_state[m]["stopped"]
                                   and epoch >= self.train_state[m]["epoch"]]
            if not self.active_methods:
                break
            self.epoch, start = epoch, time.time()
            self.down_results = {m: {"train": [], "train_residual": [], "val": [], "val_residual": [], "val_events": 0,
                                     "val_true": 0, "train_true": 0, "steps": 0, "skipped": 0, **{term: [] for term in terms[m]}}
                                 for m in self.active_methods}
            self.downstream_end_to_end_one_epoch(pretrain=pretrain)
            val_losses = self.validate_end_to_end_one_epoch(pretrain=pretrain)
            for m in self.active_methods:
                results, state, val_loss = self.down_results[m], self.train_state[m], val_losses[m]
                median = lambda key: (lambda r: r.median().item() if len(r) else float("nan"))(  # noqa: E731
                    torch.cat(results[key]))  # noqa: B023 (called within this iteration)
                row = [self._epoch_loss(m, results, "train"), val_loss, median("train_residual"), median("val_residual"),
                       sum(map(len, results["val_residual"])) / max(results["val_events"], 1)
                       ] + [self._mean(results[term]) for term in terms[m]] + [time.time() - start]
                with open(log_paths[m], "a") as f:
                    f.write("\t".join([str(epoch)] + [f"{v:.8f}" for v in row[:-1]]
                                      + [str(results["skipped"]), f"{row[-1]:.8f}"]) + "\n")
                if self.log_to_screen:
                    print(f"[{m}] Epoch {epoch}/{self.params.max_epochs - 1} | Time: {row[-1]:.2f}s"
                          + (f" | steps skipped (non-finite gradient): {results['skipped']}" if results["skipped"] else "")
                          + f"\n  Train Loss: {row[0]:.6f} | Val Loss: {row[1]:.6f}\n"
                          f"  PV residual median (cm): train {row[2]:.4f} | val {row[3]:.4f} (PV found: {row[4]:.3f})\n  "
                          + " | ".join(f"{term}: {v:.6f}" for term, v in zip(terms[m], row[5:-1], strict=True)) + "\n" + "-" * 80)
                # bests, early-stopping count and schedule first: every checkpoint then holds the next epoch's state
                new_loss, new_pv, selected, stop = self._end_of_epoch(state, epoch, val_loss, row[3], row[4])
                if new_pv:
                    self._save_checkpoint(stems[m] + "_best_pv_checkpoint.pth", epoch, True, val_loss, m)
                if selected:
                    self._save_checkpoint(stems[m] + "_checkpoint.pth", epoch, True, val_loss, m)
                self._save_checkpoint(stems[m] + "_last_checkpoint.pth", epoch, False, val_loss, m)   # to resume from
                if stop:
                    best = (f"validation PV median {state['best_pv']:.4f} cm" if state["settings"]["select_on"] == "pv"
                            else f"validation loss {state['best_loss']:.4f}")
                    print(f"[{m}] Stopping at epoch {epoch} (annealed to min_lr): best {best}")
                elif state["anneal_step"] == 1:
                    print(f"[{m}] No better {state['settings']['select_on']} for {state['settings']['patience']} "
                          f"epochs: annealing the learning rate to {state['settings']['min_lr']:g} over "
                          f"{state['settings']['anneal_epochs']} epochs")

    @staticmethod
    def _anneal_lr(state):
        """Set the optimizer's learning rates for anneal step state["anneal_step"] (1..anneal_epochs): a cosine
        from anneal_from (the rates when the anneal began) down to min_lr, reached at the last step."""
        settings, k = state["settings"], state["anneal_step"]
        f = (1 + math.cos(math.pi * k / settings["anneal_epochs"])) / 2
        for group, start in zip(state["optimizer"].param_groups, state["anneal_from"], strict=True):
            group["lr"] = settings["min_lr"] + (start - settings["min_lr"]) * f

    def _end_of_epoch(self, state, epoch, val_loss, val_pv_median, val_pv_rate):
        """
        A method's bests, early-stopping count and learning rate after an epoch (train_state[m] state, its
        settings); returns (new best loss, new best PV median, new best of the selection metric, stop).

        The selection metric (setting select_on): 'loss', the validation loss, or 'pv', the validation PV median
        among the epochs with a PV rate of at least min_pv_rate. After patience epochs without a better one (counted
        from early_stop_warmup) the method does not stop at once: the learning rate goes from where the cosine
        schedule left it down to min_lr over anneal_epochs epochs (_anneal_lr), and the method stops after the
        last of them (at once with anneal_epochs 0). Sets state["stopped"].
        """
        settings = state["settings"]
        pv_delta = settings["min_delta"] if settings["select_on"] == "pv" else 0.0
        new_pv = val_pv_median < state["best_pv"] - pv_delta and val_pv_rate >= settings["min_pv_rate"]
        new_loss = val_loss < state["best_loss"] - settings["min_delta"]
        if new_pv:
            state["best_pv"] = val_pv_median
        if new_loss:
            state["best_loss"] = val_loss
        selected = new_pv if settings["select_on"] == "pv" else new_loss
        if selected:
            state["stagnation"] = 0
        elif epoch >= settings["early_stop_warmup"]:
            state["stagnation"] += 1
        stop = False
        if state["anneal_step"] is not None:                 # annealing: one step per epoch, then stop
            if state["anneal_step"] >= settings["anneal_epochs"]:
                stop = True
            else:
                state["anneal_step"] += 1
                self._anneal_lr(state)
        elif state["stagnation"] >= settings["patience"]:
            if settings["anneal_epochs"] > 0:
                state["anneal_from"] = [group["lr"] for group in state["optimizer"].param_groups]
                state["anneal_step"] = 1
                self._anneal_lr(state)
            else:
                stop = True
        else:
            state["scheduler"].step()
        state["stopped"] = stop
        return new_loss, new_pv, selected, stop

    def downstream_end_to_end_one_epoch(self, pretrain=False):
        """One epoch over the training set: each of active_methods' heads optimised, the backbone (and track head)
        frozen. Raises if a head never got a gradient."""
        self.model.eval()
        if "pure" in self.active_methods:
            self.pure_vertex.train()
        penalty = self._missed_pv_penalty()
        for batch in tqdm(self.train_data_loader, disable=not self.log_to_screen):
            for m, (loss, _, residual, n_true) in self._batch_losses(batch, self.active_methods,
                                                                  cached=self.train_cached).items():
                state, results = self.train_state[m], self.down_results[m]
                if loss.requires_grad:
                    state["optimizer"].zero_grad(set_to_none=True)
                    loss.backward()
                    if all(torch.isfinite(p.grad).all() for p in state["parameters"] if p.grad is not None):
                        torch.nn.utils.clip_grad_norm_(state["parameters"], max_norm=1.0)
                        state["optimizer"].step()
                        results["steps"] += 1
                    else:
                        results["skipped"] += 1
                if m == "hybrid":
                    # logged as validation's: the sum over the events with a true PV (the penalty for a missed one);
                    # the gradient is still the mean L1 over the fitted ones
                    results["train"].append(loss.item() * len(residual) + penalty * (n_true - len(residual)))
                    results["train_true"] += n_true
                elif self._has_loss(m, residual):
                    results["train"].append(loss.item())
                results["train_residual"].append(residual)
        for m in self.active_methods:
            if not self.down_results[m]["steps"]:
                raise RuntimeError(f"{m} vertex head: no usable gradient reached its trainable parameters this epoch "
                                   f"({self.down_results[m]['skipped']} steps with a non-finite gradient)")

    @torch.no_grad()
    def validate_end_to_end_one_epoch(self, pretrain=False):
        """The validation set (its first pure_vertex_val_events events, default all); returns each of
        active_methods' mean loss (of the final output: no aux terms). hybrid: the mean over the events with a true
        PV of the event's L1, vertex_train_missed_pv_penalty_cm (default HYBRID_MISSED_PV_PENALTY_CM) for an event
        without a fitted PV; its loss_l1 term stays the mean over the batches with a fitted and a true PV."""
        self.model.eval()
        if "pure" in self.active_methods:
            self.pure_vertex.eval()
        max_events, n_events = getattr(self.params, "pure_vertex_val_events", None), 0
        penalty = self._missed_pv_penalty()
        for batch in tqdm(self.val_data_loader, disable=not self.log_to_screen):
            for m, (loss, terms, residual, n_true) in self._batch_losses(batch, self.active_methods, aux=False,
                                                                         cached=self.val_cached).items():
                results = self.down_results[m]
                results["val_residual"].append(residual)
                results["val_events"] += batch[0].size(0)
                results["val_true"] += n_true
                # hybrid: the batch's sum over its events with a true PV (the loss is the mean over the fitted ones)
                results["val"].append(loss.item() * len(residual) + penalty * (n_true - len(residual))
                                      if m == "hybrid" else loss.item())
                if self._has_loss(m, residual):
                    for term, value in terms.items():
                        results[term].append(value)
            n_events += batch[0].size(0)
            if max_events and n_events >= max_events:
                break
        return {m: self._epoch_loss(m, self.down_results[m], "val") for m in self.active_methods}

    def _missed_pv_penalty(self):
        """cm: hybrid's loss of an event with a true PV and no fitted one (vertex_train_missed_pv_penalty_cm,
        default HYBRID_MISSED_PV_PENALTY_CM)."""
        penalty = getattr(self.params, "vertex_train_missed_pv_penalty_cm", None)
        return self.HYBRID_MISSED_PV_PENALTY_CM if penalty is None else penalty

    def _epoch_loss(self, method, results, split):
        """A split's ('train' or 'val') epoch loss: hybrid's sum over its events with a true PV / their number,
        the others' mean over the batches."""
        if method != "hybrid":
            return self._mean(results[split])
        n_true = results[split + "_true"]
        return sum(results[split]) / n_true if n_true else float("nan")

    @staticmethod
    def _has_loss(method, residual):
        """Whether a batch's loss counts in the epoch means: hybrid's is a constant 0 when no event of the batch has
        both a fitted and a true PV."""
        return method != "hybrid" or len(residual) > 0

    @staticmethod
    def _mean(values):
        """Mean of a list; NaN (never a best loss) when empty."""
        return float(np.mean(values)) if len(values) else float("nan")

    # ------------------------------------------------------------------------------------------
    # HybridVertexHead evaluation
    # ------------------------------------------------------------------------------------------

    def setup_vertexing(self, track_ckpt):
        """
        Load the track head and build HybridVertexHead (after launch()). From params: vertex_detector (detector file),
        vertex_device, and any HybridVertexHead argument as vertex_<argument> (e.g. vertex_Bz, vertex_learn_weights), each
        only where set.
        """
        n_feat = 1 if getattr(self, "cache_combined", False) else self.params.num_layers_backbone
        self.down_model = MambaAttentionHead(
            input_dim=self.params.embed_dim, num_layers=0,
            num_embedder_layers=self.params.num_embedder_layers,
            d_state=64, d_conv=4, expand=2, num_feature_layers=n_feat,
            num_prototypes=self.params.max_gt_classes,
            embed_method=getattr(self.params, "embed_method", "add")).to(self.device)

        self.track_ckpt = track_ckpt
        # strict: a mismatched checkpoint raises instead of half-loading
        self.down_model.load_state_dict(self._load_checkpoint_state(track_ckpt, "model_state_dict")[1])
        self.down_model.eval()

        # HybridVertexHead arguments set in params as vertex_<argument>
        names = HybridVertexHead.setting_names()
        settings = {name: getattr(self.params, "vertex_" + name) for name in names
                    if getattr(self.params, "vertex_" + name, None) is not None}
        # HybridVertexHead's device (vertex_device, e.g. cuda or cpu; default: the trainer's)
        self.vertex_device = torch.device(getattr(self.params, "vertex_device", None) or self.device)
        detector = getattr(self.params, "vertex_detector", None)
        head = HybridVertexHead.from_detector(detector, **settings) if detector else HybridVertexHead(**settings)
        self.vertex_head = head.to(self.vertex_device).eval()
        self.vertex_head.tracks.start_acts()       # boots while the first batches run

    def _vertex_head_chunk(self, records):
        """
        HybridVertexHead once over several loader batches (vertexing.head_inputs), on vertex_device. Returns each batch's
        (vertex_estimate, fit_is_valid, per event: usable, acts_failed, acts_refit_failed (0 without) track counts and
        vertex_from_fallback), on the CPU; and the whole chunk's inputs and outputs.
        """
        inputs = vertexing.head_inputs(records, self.vertex_head.tracks.min_hits)
        result = self.vertex_head(**{key: value.to(self.vertex_device) for key, value in inputs.items()})
        sizes = [r["mask"].shape[0] for r in records]
        zeros = torch.zeros_like(result["track_quality_mask"])
        counts = torch.stack([result.get(k, zeros).sum(dim=-1) for k in ("track_quality_mask", "acts_failed",
                                                                          "acts_refit_failed")]
                             + [result["vertex_from_fallback"].to(zeros.dtype)], dim=-1)
        return list(zip(result["vertex_estimate"].cpu().split(sizes), result["fit_is_valid"].cpu().split(sizes),
                        counts.cpu().split(sizes), strict=True)), inputs, result

    # ------------------------------------------------------------------------------------------
    # TrackScorer: the track export it trains on, and a trained one in the evaluation
    # ------------------------------------------------------------------------------------------

    def _track_fingerprint(self, track_ckpt, **data):
        """make_fingerprint of the vertex fit's tracks (after setup_vertexing): checkpoints, detector file, ACTS inputs
        and track settings; data: DATA_SETTINGS."""
        settings, files = self.vertex_head.track_settings()
        settings["track_head_layer_weights"] = getattr(self, "eval_combine_weights", None)
        return make_fingerprint(
            {"backbone": self.params.pretrained_ckpt, "track_head": track_ckpt,
             "detector": getattr(self.params, "vertex_detector", None),
             "acts_worker": vertexing.acts.ACTS_WORKER_SCRIPT if settings["use_acts"] else None, **files}, {**settings, **data})

    def _export_loader(self, split, first, events, batch_size):
        """The dataset of split (train or test) and a loader of its events first to first + events, in order."""
        params = copy.copy(self.params)
        # the training set is filtered in order: its first events are the same whatever its limit
        params.limit_data, params.limit_size = True, first + events if split == "train" else 1
        train, _, test, _ = get_data_loader(params, False)
        loader = {"train": train, "test": test}[split]
        dataset = loader.dataset
        if first < 0 or events < 1 or first + events > len(dataset):
            raise ValueError(f"events {first} to {first + events} of the {split} set, which has {len(dataset)}")
        dataset.return_reg = True
        return dataset, torch.utils.data.DataLoader(
            torch.utils.data.Subset(dataset, range(first, first + events)), batch_size=batch_size, shuffle=False,
            num_workers=self.params.num_data_workers, pin_memory=torch.cuda.is_available(), collate_fn=loader.collate_fn)

    @torch.no_grad()
    def export_tracks(self, split, first, events, path, batch_size, alter="none", alter_seed=0, **sizes):
        """
        Writes the vertex fit's tracks of a split's (train or test) events first to first + events, with their truth and
        backbone features (vertexing.pool_features), to the new folder path (TrackExportWriter); after setup_vertexing.

        Args:
            batch_size: events per backbone call.
            alter, sizes: the hits altered before the backbone (variation.alteration: its kind and settings), the truth
                moved with the beam; alter_seed: its random numbers' (they also depend on batch_size).
        """
        if self.vertex_methods != ["hybrid"] or self.vertex_head.scorer is not None or self.vertex_head.tracks.learn_weights:
            raise ValueError("the export is of the untrained hybrid's tracks: vertex_method hybrid, no scorer, no learn_weights")
        hits = alteration(alter, self.vertex_head.tracks.detector, **sizes)
        dataset, loader = self._export_loader(split, first, events, batch_size)
        root = self.params.data_root if split == "train" else self.params.data_root_test
        writer = TrackExportWriter(path, self._track_fingerprint(
            self.track_ckpt, split=split, data_root=os.path.abspath(root), dataset_events=len(dataset.memmap_feature),
            events=[first, first + events], truth_radius=self.params.truth_radius, alter=alter, alter_hits=hits,
            alter_seed=alter_seed if hits else None), events, self.params.embed_dim)

        def finish(records):
            """The tracks of these batches (the background thread)."""
            t0 = time.perf_counter()
            for r in records:
                r["truth"] = self._truth_labels(r["reg"], r["label"], r["mask"])
            inputs = vertexing.head_inputs(records, self.vertex_head.tracks.min_hits)
            truth = vertexing.batch_truth(inputs, records)
            t1 = time.perf_counter()
            features = inputs.pop("track_features")
            tracks = self.vertex_head.tracks(**{key: value.to(self.vertex_device) for key, value in inputs.items()})[1]
            t2 = time.perf_counter()
            writer.add({key: value.cpu() for key, value in tracks.items()}, features, truth)
            for stage, seconds in (("truth", t1 - t0), ("tracks", t2 - t1), ("write", time.perf_counter() - t2)):
                timing[stage] += seconds

        timing = dict.fromkeys(("data", "backbone", "track_head", "to_cpu", "waiting", "truth", "tracks", "write"), 0.0)
        generator = torch.Generator().manual_seed(alter_seed)
        self._run_frozen(loader, finish, timing, track_features=True, alter=lambda *batch: self._altered(
            *batch, generator, hits) if hits else batch)
        writer.close()
        print("[export] ms/event: " + "  ".join(f"{k} {v / events * 1e3:.1f}" for k, v in timing.items()))

    def _altered(self, grouped, label, reg, mask, generator, hits):
        """A loader batch with alter_hits's settings hits: the hits, and their truth with them."""
        grouped, mask, kept = alter_hits(grouped, mask, self.vertex_head.tracks.detector.normalization, generator=generator,
                                         pad_value=PAD_VALUE, **hits)
        label, reg = label.gather(1, kept), reg.gather(1, kept.unsqueeze(-1).expand(-1, -1, reg.shape[-1])).clone()
        reg[..., 3:5] += reg.new_tensor(hits.get("beam_shift", (0.0, 0.0)))
        return grouped, label, reg, mask

    def _load_track_scorer(self, path):
        """A trained TrackScorer's file (train_track_scorer.py), its settings set in params (vertex_<name>, where not
        set yet) for setup_vertexing."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        for name, value in {**saved["head_settings"], "scorer": saved["scorer"]}.items():
            if getattr(self.params, "vertex_" + name, None) is None:
                self.params["vertex_" + name] = value
        return saved

    def inference(self, checkpoint_path, max_events=None, pretrain=True, save_csv=False, csv_output_path=None,
                  pure_checkpoint_path=None, vertex_checkpoint_path=None, track_scorer_path=None, save_events=False):
        """
        Sets up each of vertex_methods (hybrid: setup_vertexing; pure: PureVertexing with the checkpoint's
        settings and weights), then run_vertexing over at most max_events (None: all). Per method: the metrics
        appended to the run log (after a "vertex_method: <method>" line, except hybrid) and, with save_csv, the
        per-point CSV (hybrid: csv_output_path, default the run folder's data/; others: that name + _<method>, with
        the method's hit-to-vertex-slot assignment as pred_assignment and confidence). Unless no_output, the
        metrics JSON (metrics/: inputs, the track settings (TrackBuilder.track_fit_config), metrics: hybrid's,
        <method>_metrics: the others'). With params.residual_table (default on): residual_table printed and logged.

        Args:
            checkpoint_path: track-head checkpoint (hybrid); pure_checkpoint_path: PureVertexHead checkpoint
            (pure); vertex_checkpoint_path: trained HybridVertexHead checkpoint (hybrid, then built with learn_weights;
            None: the untrained hybrid); track_scorer_path: a trained TrackScorer for the hybrid (instead; ValueError
            when it was trained on tracks made otherwise); pretrain: backbone features (True) or raw points; save_csv,
            csv_output_path: the CSVs; save_events: hybrid's scores per event (scores.event_record) printed and written
            beside the metrics JSON as <name>_events.npz.

        Returns:
            run_vertexing's dict.
        """
        if self.world_size > 1:
            raise RuntimeError("the vertex eval runs in one process (its metrics are not gathered across ranks): "
                               "run it with python, not torchrun")
        if "hybrid" in self.vertex_methods:
            if vertex_checkpoint_path:
                self.params["vertex_learn_weights"] = True
            saved = self._load_track_scorer(track_scorer_path) if track_scorer_path else None
            self.setup_vertexing(checkpoint_path)
            if saved:
                check_fingerprint(saved["fingerprint"], self._track_fingerprint(checkpoint_path), ignore=DATA_SETTINGS)
                self.vertex_head.scorer.load_state_dict(saved["state_dict"])
            if vertex_checkpoint_path:
                self.load_checkpoint(vertex_checkpoint_path, inference=True, method="hybrid")
        if "pure" in self.vertex_methods:
            saved = torch.load(pure_checkpoint_path, map_location="cpu", weights_only=False).get("params") or {}
            # a head trained on a layer-combined cache: its layer weights
            self.pure_combine_weights = saved.get("pure_vertex_combine_weights")
            self.setup_pure_vertexing(saved)
            self.load_checkpoint(pure_checkpoint_path, inference=True, method="pure")
            self.pure_vertex.eval()
        results = self.run_vertexing(pretrain=pretrain, max_events=max_events, save_csv=save_csv, save_events=save_events)
        if self.world_rank == 0:
            for method, result in results.items():
                if method != "hybrid":
                    self.log_infile(f"vertex_method: {method}")
                write_metrics_log(result["metrics"], self.logfile)
                if save_csv:
                    result["csv_output_path"] = (lambda path: path if method == "hybrid" else f"_{method}".join(
                        os.path.splitext(path)))(csv_output_path or self.csv_path)
                    write_per_point_csv(result["per_point"], result["csv_output_path"])
                    print(f"[vertex] wrote {result['csv_output_path']} ({len(result['per_point']['batch_idx'])} points)")
            if getattr(self.params, "residual_table", True):
                table = residual_table(results)
                print("\n".join("[vertex] " + line for line in table))
                self.log_infile("\n".join(table))
            if save_events and "hybrid" in results:
                np.savez_compressed(path := os.path.splitext(self.metrics_path)[0] + "_events.npz", **results["hybrid"]["events"])
                scores = summary(results["hybrid"]["events"])
                print("\n".join("[vertex] " + line for line in [*scores, f"wrote {path}"]))
                self.log_infile("\n".join(scores))
            if not getattr(self.params, "no_output", False):
                record = {"config": self.config, "yaml_config": os.path.abspath(self.params._yaml_filename),
                          "pretrained_ckpt": self.params.pretrained_ckpt}
                if "hybrid" in results:
                    record.update(track_ckpt=os.path.abspath(checkpoint_path),
                                  track_fit_config=self.vertex_head.tracks.track_fit_config())
                    if vertex_checkpoint_path:
                        record.update(vertex_ckpt=os.path.abspath(vertex_checkpoint_path))
                    if track_scorer_path:
                        record.update(track_scorer=os.path.abspath(track_scorer_path))
                if "pure" in results:
                    record.update(pure_ckpt=os.path.abspath(pure_checkpoint_path))
                record["max_eval_events"] = max_events
                record.update({"metrics" if method == "hybrid" else f"{method}_metrics": result["metrics"]
                               for method, result in results.items()})
                with open(self.metrics_path, "w") as f:
                    json.dump(record, f, indent=2)
                print(f"[vertex] wrote {self.logfile}\n[vertex] wrote {self.metrics_path}")
        return results

    def _layer_features(self, pre_embed, weights=None):
        """
        torch.stack(pre_embed), collapsed with weights (default eval_combine_weights) when set (a head trained on
        a --combine_layers cache).
        """
        feature = torch.stack(pre_embed)
        weights = getattr(self, "eval_combine_weights", None) if weights is None else weights
        if weights is None:
            return feature
        return torch.einsum("lbnd,l->bnd", feature, feature.new_tensor(weights)).unsqueeze(0)

    def _pure_features(self, pre_embed):
        """The pure head's features: torch.stack(pre_embed), collapsed with pure_combine_weights when set
        (never the track head's eval_combine_weights)."""
        weights = getattr(self, "pure_combine_weights", None)
        return torch.stack(pre_embed) if weights is None else self._layer_features(pre_embed, weights)

    @torch.no_grad()
    def _run_frozen(self, loader, finish, timing, max_events=None, pretrain=True, pure_probs=False, track_features=False,
                    alter=None):
        """
        The frozen backbone, the track head and the pure head (as in vertex_methods) once per batch of loader, in full
        fp32; finish(records), CPU copies of vertex_chunk_events events (default 32), runs in a background thread
        while the GPU runs the next batches.

        Args:
            timing: the seconds busy with data, backbone, track_head, pure_head, to_cpu and waiting are added; and wall.
            max_events: limit (None: all); pretrain: backbone features or raw points; pure_probs: keep the pure head's class
                and mask probabilities; track_features: records get track_features (vertexing.pool_features).
            alter: function of the batch's grouped, label, reg, mask, returning them changed.

        A record: first_event, grouped (B, N, 4), label, reg, mask; hybrid: class_probs, mask_probs; pure: pure.
        """
        hybrid, pure = "hybrid" in self.vertex_methods, "pure" in self.vertex_methods
        self.model.eval()
        # full fp32: no TF32 in matrix multiplies or convolutions
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        chunk_events = int(getattr(self.params, "vertex_chunk_events", None) or 32)
        pending = []        # loader batches waiting for the background thread (CPU copies)
        job = [None]
        # the main loop's own stream only (HybridVertexHead runs on another)
        sync = torch.cuda.current_stream().synchronize if torch.cuda.is_available() else (lambda: None)
        clock = [time.perf_counter()]
        start, n_seen = clock[0], 0

        def lap(stage):
            sync()
            now = time.perf_counter()
            timing[stage] += now - clock[0]
            clock[0] = now

        def flush():
            """Hands the pending batches to the background thread once it has finished the previous chunk."""
            if job[0] is not None:
                job[0].result()
                job[0] = None
                lap("waiting")
            if pending:
                job[0] = pool.submit(torch.no_grad()(finish), list(pending))      # (grad mode is per thread)
                pending.clear()

        with ThreadPoolExecutor(max_workers=1) as pool:     # shut down on errors too
            for batch in tqdm(loader):
                if len(batch) != 4:
                    raise RuntimeError("loader must yield (grouped, label, knearest, reg): the test set with "
                                       "params.return_reg_test = True before launch(), a training set with its "
                                       "dataset's return_reg = True")
                grouped, label, _, reg = batch
                if max_events:      # the last batch: only the events still wanted
                    grouped, label, reg = (t[:max_events - n_seen] for t in (grouped, label, reg))
                b, c = grouped.size(0), grouped.size(-1)
                grouped = grouped.reshape(b, -1, c)
                mask = grouped[..., 0] != PAD_VALUE
                if alter is not None:
                    grouped, label, reg, mask = alter(grouped, label, reg, mask)
                inputs, input_mask = grouped.to(self.device), mask.to(self.device)
                lap("data")

                if pretrain:
                    _, pre_embed, _ = self.model(inputs, return_z=True)
                    lap("backbone")
                record = {"first_event": n_seen, "grouped": grouped, "label": label, "reg": reg, "mask": mask}
                if hybrid:
                    out = (self.down_model(inputs, self._layer_features(pre_embed), pretrain=True,
                                           padding_mask=input_mask) if pretrain
                           else self.down_model(inputs, feature=None))
                    if track_features:
                        record["track_features"] = vertexing.pool_features(pre_embed, out["mask_probs"].float(), input_mask)
                    lap("track_head")
                if pure:
                    outputs, raw = self.pure_vertex(inputs, self._pure_features(pre_embed), input_mask)
                    lap("pure_head")

                if hybrid:
                    record.update(class_probs=out["class_probs"].cpu(), mask_probs=out["mask_probs"].cpu())
                    if track_features:
                        record["track_features"] = record["track_features"].cpu()
                if pure:
                    record["pure"] = (outputs["vertex_estimate"].cpu(), outputs["fit_is_valid"].cpu(),
                                         *(raw[k].cpu() if pure_probs else None
                                           for k in ("vertex_class_probs", "vertex_mask_probs")))
                pending.append(record)
                lap("to_cpu")
                n_seen += b
                last = bool(max_events) and n_seen >= max_events
                if last or n_seen - pending[0]["first_event"] >= chunk_events:
                    flush()
                if last:
                    break
            flush()              # the loader ended with a partial chunk
            flush()              # and waits for it
        timing["wall"] = time.perf_counter() - start

    @torch.no_grad()
    def run_vertexing(self, pretrain=True, max_events=None, save_csv=False, save_events=False):
        """
        The backbone once per loader batch, then each of vertex_methods on it. hybrid: the track head per loader batch,
        HybridVertexHead per vertex_chunk_events events (default 32). pure: PureVertexing per loader batch. The truth
        labels, HybridVertexHead, the metrics inputs and the CSV rows run in a background thread on CPU copies while the
        GPU runs the next batches.

        Args:
            pretrain: backbone features (True) or raw points (hybrid only); max_events: limit (None: all); save_csv:
            build the CSVs; save_events: hybrid's scores.event_record.

        Returns:
            dict vertex_method -> dict: metrics (incl. time_<stage>_ms_per_event), vertex_estimate, vertex_target
            (n, 3), fit_is_valid (n,) (the method's PV is valid and the truth PV is defined), timing (seconds busy
            per stage, shared; truth, vertex_head and csv overlap the others), per_point (with save_csv), events (with
            save_events).
        """
        methods = self.vertex_methods
        hybrid, pure = "hybrid" in methods, "pure" in methods
        if pure and not pretrain:
            raise ValueError("vertex_method pure needs the backbone features (pretrain=True)")
        scorer = self.vertex_head.scorer if hybrid else None
        est, reco_valid, per_point = ({m: [] for m in methods} for _ in range(3))
        tgt, truth_valid, track_counts, events = [], [], [], []
        # HybridVertexHead on the GPU queues on its own stream, so the main loop's syncs and copies do not wait for it
        stream = torch.cuda.Stream(self.vertex_device) if hybrid and self.vertex_device.type == "cuda" else None

        def finish(records):
            """Truth labels and HybridVertexHead over these batches, then each method's metrics inputs and CSV rows (the
            background thread)."""
            t0 = time.perf_counter()
            for r in records:
                r["truth"] = self._truth_labels(r["reg"], r["label"], r["mask"])
            t1 = time.perf_counter()
            if hybrid:
                with torch.cuda.stream(stream) if stream is not None else nullcontext():
                    fitted, inputs, fit = self._vertex_head_chunk(records)
            t2 = time.perf_counter()
            if hybrid and save_events:
                events.append(event_record(fit, vertexing.batch_truth(inputs, records)))
            for i, r in enumerate(records):
                # per method: the PV, its validity, the class and mask probabilities of the CSV's assignment
                found = {}
                if hybrid:
                    found["hybrid"] = (*fitted[i][:2], r["class_probs"], r["mask_probs"])
                    track_counts.append(fitted[i][2])
                if pure:
                    found["pure"] = r["pure"]
                for m, (vertex, valid, class_probs, mask_probs) in found.items():
                    if save_csv:
                        per_point[m].append(per_point_columns(
                            r["first_event"], r["grouped"], r["label"], r["reg"], r["mask"], class_probs, mask_probs,
                            vertex, r["truth"]["vertex_target"].masked_fill(~r["truth"]["vertex_valid"][:, None],
                                                                            float("nan")), r["truth"]["hit_vertex"]))
                    est[m].append(vertex)
                    reco_valid[m].append(valid)
                tgt.append(r["truth"]["vertex_target"])
                truth_valid.append(r["truth"]["vertex_valid"])
            timing["truth"] += t1 - t0
            if hybrid:
                timing["vertex_head"] += t2 - t1
            timing["csv"] += time.perf_counter() - t2

        stages = (("data", "backbone") + ("track_head",) * hybrid + ("pure_head",) * pure
                  + ("to_cpu", "waiting", "truth") + ("vertex_head",) * hybrid + ("csv",))
        timing = dict.fromkeys(stages, 0.0)
        vertexing.ACTS_TIMING.update(start_s=0.0, propagate_s=0.0, states=0, restarts=0)
        self._run_frozen(self.val_data_loader, finish, timing, max_events, pretrain, save_csv,
                         track_features=scorer is not None and scorer.feature_dim > 0)
        wall = timing["wall"]

        tgt, truth_valid = torch.cat(tgt), torch.cat(truth_valid)
        n_events = max(len(truth_valid), 1)
        if hybrid:
            timing["acts_start"] = vertexing.ACTS_TIMING["start_s"]
            timing["acts_propagate"] = vertexing.ACTS_TIMING["propagate_s"]
        output = {}
        for m in methods:
            vertex, valid = torch.cat(est[m]), torch.cat(reco_valid[m])
            ok = valid & truth_valid
            metrics = compute_vertex_metrics(vertex, tgt, ok)
            # fit_valid_rate: valid PVs among the events with a truth PV (the accuracies are over those)
            metrics.update(n_events=len(ok), truth_valid_rate=truth_valid.float().mean().item(),
                           fit_valid_rate=valid[truth_valid].float().mean().item())
            if m == "hybrid":
                counts = torch.cat(track_counts).double()
                usable, acts_failed, refit_failed, _ = counts.mean(dim=0).tolist()
                metrics.update(usable_tracks_per_event=usable)
                # the fallback PVs (found with a looser preselection): their share of the valid fits and both
                # groups' rmse
                fallback, error = counts[:, 3].bool(), (vertex - tgt).double().norm(dim=-1)
                rmse = lambda sel: error[sel].pow(2).mean().sqrt().item() if sel.any() else float("nan")  # noqa: E731, B023
                metrics.update(pv_fallback_rate=fallback[ok].double().mean().item() if ok.any() else float("nan"),
                               rmse_3d_finder=rmse(ok & ~fallback), rmse_3d_fallback=rmse(ok & fallback))
                if self.vertex_head.tracks.use_acts:
                    metrics.update(acts_failed_per_event=acts_failed, acts_refit_failed_per_event=refit_failed,
                                   acts_worker_restarts=vertexing.ACTS_TIMING["restarts"])
            metrics.update({f"time_{k}_ms_per_event": v / n_events * 1e3 for k, v in timing.items()})
            if self.log_to_screen:
                print(("[vertex] " if m == "hybrid" else f"[vertex:{m}] ")
                      + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                                  for k, v in metrics.items() if not k.startswith("time_")))
            output[m] = {"metrics": metrics, "vertex_estimate": vertex.cpu(), "vertex_target": tgt.cpu(),
                         "fit_is_valid": ok.cpu(), "timing": timing}
            if m == "hybrid" and save_events:
                output[m]["events"] = concat_records(events)
            if save_csv:
                output[m]["per_point"] = {k: np.concatenate([p[k] for p in per_point[m]]) for k in CSV_COLUMNS}
        if self.log_to_screen:
            print(f"[vertex] time over {len(truth_valid)} events: {wall:.1f} s ({wall / n_events * 1e3:.1f} ms/event); "
                  f"busy time per stage (truth, vertex_head and csv run alongside the others; waiting: for them)")
            for k in stages:
                print(f"[vertex]   {k:14s} {timing[k]:8.2f} s  {timing[k] / n_events * 1e3:8.2f} ms/event  "
                      f"{timing[k] / max(wall, 1e-12):6.1%}")
            if hybrid and (timing["acts_start"] or timing["acts_propagate"]):
                print(f"[vertex]     of which ACTS: worker start {timing['acts_start']:.2f} s, propagation "
                      f"{timing['acts_propagate']:.2f} s ({vertexing.ACTS_TIMING['states']} track states)")
        return output
