"""Chemprop 1.6.1 directed message passing. No local model implementation.

Build the reference batch once. Reindex its features for shuffled mini-batches.
The tests compare every reindexed tensor and network predictions to constructing
each minibatch with Chemprop directly. The native path is also available.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from aldock.models import split_indices
from aldock.study.parameters import DEFAULT, Network


class Graphs:
    def __init__(self, smiles, cached=True):
        from chemprop.features import BatchMolGraph, MolGraph

        self.graphs = [MolGraph(s) for s in smiles]
        self.batch_type = BatchMolGraph
        self.cached = cached
        if cached:
            self.full = BatchMolGraph(self.graphs)
            self.offsets = [np.asarray(self.full.a_scope), np.asarray(self.full.b_scope)]

    @staticmethod
    def remap(loc):
        sizes = loc[:, 1]
        new_start = 1 + np.cumsum(sizes) - sizes
        move = np.r_[0, np.repeat(new_start - loc[:, 0], sizes)]
        indices = np.arange(len(move)) - move
        return list(zip(new_start.tolist(), sizes.tolist(), strict=True)), move, indices

    def pack(self, indices):
        ix = np.asarray(indices, dtype=int)
        mini = [self.graphs[int(j)] for j in ix]
        if not self.cached:
            return self.batch_type(mini)
        graph = copy.copy(self.full)
        graph.mol_graphs = mini
        (graph.a_scope, _, atoms), (graph.b_scope, db, bonds) = [
            self.remap(o[ix]) for o in self.offsets
        ]
        graph.n_atoms = len(atoms)
        graph.n_bonds = len(bonds)
        graph.f_atoms = torch.from_numpy(self.full.f_atoms.numpy()[atoms])
        graph.f_bonds = torch.from_numpy(self.full.f_bonds.numpy()[bonds])
        src = self.full.a2b.numpy()[atoms]
        width = max(1, int(np.count_nonzero(src, axis=1).max()))
        adj = src[:, :width]
        graph.max_num_bonds = width
        graph.a2b = torch.from_numpy(
            np.where(
                adj != 0,
                adj
                + np.r_[
                    0,
                    np.repeat(
                        np.asarray([start for start, _ in graph.b_scope]) - self.offsets[1][ix, 0],
                        self.offsets[0][ix, 1],
                    ),
                ][:, None],
                0,
            )
        )
        da_per_bond = np.r_[
            0,
            np.repeat(
                np.asarray([start for start, _ in graph.a_scope]) - self.offsets[0][ix, 0],
                self.offsets[1][ix, 1],
            ),
        ]
        graph.b2a = torch.from_numpy(self.full.b2a.numpy()[bonds] + da_per_bond)
        graph.b2revb = torch.from_numpy(self.full.b2revb.numpy()[bonds] + db)
        graph.b2b = graph.a2a = graph.b2br = None
        return graph


def native_config(device, options=DEFAULT.network):
    """Use the Chemprop 1.6.1 directed message passing network and featurizer."""
    from chemprop.args import TrainArgs

    if version("chemprop") != "1.6.1":
        raise ValueError("The study uses Chemprop 1.6.1")

    cfg = TrainArgs().parse_args(
        ["--data_path", "in_memory.csv", "--dataset_type", "regression", "--quiet"]
    )
    cfg.task_names = ["score"]
    cfg.device = torch.device(device)
    assert (cfg.hidden_size, cfg.depth, cfg.dropout, cfg.aggregation, cfg.ffn_num_layers) == (
        300,
        3,
        0.0,
        "mean",
        2,
    )
    for field in (
        "hidden_size",
        "depth",
        "dropout",
        "ffn_num_layers",
        "epochs",
        "warmup_epochs",
        "batch_size",
        "init_lr",
        "max_lr",
        "final_lr",
    ):
        setattr(cfg, field, getattr(options, field))
    cfg.ffn_hidden_size = options.hidden_size
    return cfg


@dataclass
class Member:
    network: torch.nn.Module
    center: float
    scale: float
    validation: np.ndarray
    seed: int
    split_seed: int
    epoch: int
    best_loss: float
    options: Network = DEFAULT.network

    @torch.inference_mode()
    def predict_batch(self, batch):
        self.network.eval()
        return self.network([batch]).flatten() * self.scale + self.center

    def predict(self, graphs, indices, batch=50):
        if not len(indices) or batch < 1:
            raise ValueError("Empty graph prediction")
        return (
            torch.cat(
                [
                    self.predict_batch(graphs.pack(indices[s : s + batch]))
                    for s in range(0, len(indices), batch)
                ]
            )
            .cpu()
            .numpy()
        )

    def save(self, dest: Path):
        state = dict(
            chemprop=version("chemprop"),
            seed=int(self.seed),
            split_seed=int(self.split_seed),
            center=float(self.center),
            scale=float(self.scale),
            validation=self.validation.tolist(),
            restored_epoch=int(self.epoch),
            validation_loss=float(self.best_loss),
            weights={k: v.detach().cpu() for k, v in self.network.state_dict().items()},
        )
        if self.options != DEFAULT.network:
            state["options"] = self.options.model_dump()
        tmp = dest.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(dest)

    @classmethod
    def load(cls, path, device="cpu"):
        from chemprop.models import MoleculeModel

        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["chemprop"] != version("chemprop"):
            raise ValueError("Checkpoint Chemprop version does not match")
        options = Network.model_validate(state.get("options", {}))
        native = MoleculeModel(native_config(device, options))
        native.load_state_dict(state["weights"], strict=True)
        return cls(
            native.to(device).eval(),
            state["center"],
            state["scale"],
            np.asarray(state["validation"], dtype=int),
            state["seed"],
            state["split_seed"],
            state["restored_epoch"],
            state["validation_loss"],
            options,
        )


def fit_member(
    graphs, train, target, spec, seed, groups=None, *, split_seed=None, options=DEFAULT.network
):
    from chemprop.models import MoleculeModel
    from chemprop.nn_utils import NoamLR

    cfg = native_config(spec.device, options)
    split_seed = seed if split_seed is None else split_seed
    train = np.asarray(train, dtype=int)
    target = np.asarray(target, dtype=float)
    if (
        not len(train)
        or len(np.unique(train)) != len(train)
        or len(train) != len(target)
        or not np.isfinite(target).all()
    ):
        raise ValueError("Training rows and targets must be finite and aligned")
    fit, val = split_indices(len(train), spec, split_seed, groups=groups)
    if not len(val):
        raise ValueError("Internal validation is required")
    # Training score vectors contain outer-training labels only.
    mu, scale = float(target[fit].mean()), float(target[fit].std()) or 1.0
    yy = torch.tensor((target - mu) / scale, dtype=torch.float32, device=spec.device)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = MoleculeModel(cfg).to(spec.device)
    optimizer = torch.optim.Adam(net.parameters(), lr=cfg.init_lr)
    batch = cfg.batch_size
    scheduler = NoamLR(
        optimizer=optimizer,
        warmup_epochs=[cfg.warmup_epochs],
        total_epochs=[cfg.epochs],
        steps_per_epoch=int(np.ceil(len(fit) / batch)),
        init_lr=[cfg.init_lr],
        max_lr=[cfg.max_lr],
        final_lr=[cfg.final_lr],
    )

    def pack(indices):
        return graphs.pack(indices)

    def chunks(indices):
        for start in range(0, len(indices), batch):
            yield indices[start : start + batch]

    valid_graphs = [pack(train[ii]) for ii in chunks(val)]

    @torch.inference_mode()
    def estimate(batches):
        net.eval()
        return torch.cat([net([g]).flatten() for g in batches])

    best = float("inf")
    best_epoch = 0
    state = None
    for epoch in range(1, cfg.epochs + 1):
        net.train()
        for ii in chunks(rng.permutation(fit)):
            optimizer.zero_grad(set_to_none=True)
            pred = net([pack(train[ii])]).flatten()
            loss = torch.nn.functional.mse_loss(pred, yy[ii])
            loss.backward()
            optimizer.step()
            scheduler.step()
        mse = float((estimate(valid_graphs) - yy[val]).square().mean())
        if mse < best:
            state = copy.deepcopy(net.state_dict())
            best = mse
            best_epoch = epoch
        if epoch - best_epoch >= options.patience:
            break
    if state is None:
        raise ValueError("Graph fit did not converge")
    net.load_state_dict(state)
    return Member(net.eval(), mu, scale, val, int(seed), int(split_seed), best_epoch, best, options)


def graph_regression(graphs, train, target, test, spec, seed, groups):
    """Single native D-MPNN for the fixed model comparison."""
    if np.intersect1d(train, test).size:
        raise ValueError("Validation leakage")
    model = fit_member(graphs, train, target, spec, seed, groups)
    return model.predict(graphs, test), len(model.validation), model.epoch


def ensemble_predictions(models, graphs, indices, batch=50):
    if len(models) < 2 or len(set(v.seed for v in models)) != len(models):
        raise ValueError("An uncertainty ensemble needs distinct model seeds")
    preds = np.stack([m.predict(graphs, indices, batch) for m in models]).astype(np.float64)
    return preds.mean(0), preds.std(0, ddof=0)


def fit_committee(
    graphs, train, target, spec, seed, groups=None, members=5, *, options=DEFAULT.network
):
    """Use a common split and different network and minibatch seeds."""
    if members < 2:
        raise ValueError("At least two members are required")
    from aldock.models import initialize

    nets = []
    for i in range(members):
        local = int(seed) + i * 100003
        initialize(local)
        nets.append(
            fit_member(
                graphs, train, target, spec, local, groups, split_seed=int(seed), options=options
            )
        )
    return nets
