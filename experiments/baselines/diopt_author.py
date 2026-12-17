"""Adapters for the pinned DiOpt training components used in formal transport runs."""

import ast
import importlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

from experiments.baselines import diopt_upstream as upstream


def load_components(device):
    upstream.load_diffusion()
    directory = upstream.CACHE.resolve()
    for name in ("diffopt", "q_transform"):
        if name in sys.modules and (directory / f"{name}.py") != Path(sys.modules[name].__file__).resolve():
            raise ImportError(f"An unrelated {name} module is loaded")
    sys.path.insert(0, str(directory))
    try:
        trainer = importlib.import_module("diffopt").DiffOpt
    finally:
        sys.path.remove(str(directory))
    # Import the author's Buffer verbatim without executing their CLI, GPU selection or benchmark dependencies.
    path = directory / "method_new.py"
    tree = ast.parse(path.read_bytes(), str(path))
    buf, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Buffer"]
    namespace = {"torch": torch, "DEVICE": device}
    exec(compile(ast.Module(body=[buf], type_ignores=[]), str(path), "exec"), namespace)
    return trainer, namespace["Buffer"]


def author_eval_score(score):
    """Monotone representation of feasible sigmoid(-J) for nonnegative transport costs."""
    if score.failure:
        return -math.inf
    if score.feasible:
        if score.objective < 0:
            raise ValueError("Expected a nonnegative transport objective")
        # Only the ordering reaches argmax / Buffer.replace. Sigmoid(-J) underflows on raw water costs.
        return 1. / (1. + score.objective)
    return -score.violation


class AuthorTransport:
    def __init__(self, problems, labels, config, device):
        torch.set_default_dtype(torch.float64)
        self.problems = problems
        self.trainX = torch.stack([p.condition for p in problems])
        self._ydim = problems[0].capacity.edges
        self.nknowns = 0
        self.neq = 1
        self.references = torch.tensor([labels[p.graph_sha256][1].objective for p in problems], device=device)[:, None]
        self.labels = torch.stack([labels[p.graph_sha256][0] for p in problems])
        shares = self.labels.new_zeros(len(problems), self._ydim)
        for i, p in enumerate(problems):
            shares[i, :p.m] = p.decode(self.labels[i])
        # Upstream revisits the selected completed design in Buffer.replace. Map conditions to instances.
        self.training_indices = {x.detach().cpu().contiguous().numpy().tobytes(): i
                                 for i, x in enumerate(self.trainX)}
        if len(self.training_indices) != len(problems):
            raise ValueError("Duplicate training conditions need a shared instance mapping")
        trainer_cls, buffer_cls = load_components(device)
        self.buffer = buffer_cls(self, len(problems))
        self.buffer.reset(self.labels, shares)
        # Public benchmarks initialize from feasible reference labels. Real transport labels may violate pressure.
        self.buffer.viol.copy_(shares.new_tensor([author_eval_score(labels[p.graph_sha256][1])
                                                   for p in problems])[:, None])
        args = SimpleNamespace(policy_type="Diffusion", noise_ratio=1., beta_schedule="cosine",
                               n_timesteps=config.timesteps, behavior_sample=4, eval_sample=config.eval_samples,
                               deterministic=False, chosen=1, weighted=True, aug=True, gradient=False,
                               q_transform="qadv", train_sample=config.train_samples, entropy_alpha=0.,
                               diffusion_lr=config.learning_rate, action_gradient_steps=20, ratio=.1,
                               ac_grad_norm=2., action_lr=.03)
        self.trainer = trainer_cls(args, self.buffer, self, self.trainX.shape[1], self._ydim - 1,
                                   self.training_scores, device)
        self.calls = 0

    def training_scores(self, states, actions, labels, references, indices, objective_phase, extra2, return_com):
        full = actions.new_zeros(len(actions), self._ydim)
        ids = indices.tolist()
        values, minima = [], {}
        for i, graph_id in enumerate(ids):
            p = self.problems[graph_id]
            x = p.decode(actions[i])
            s = p.score(x)
            self.calls += 1
            full[i, :p.m] = x
            v = None
            if not s.failure:
                v = 0. if s.feasible else -s.violation
                if s.feasible and objective_phase:
                    v += .1 * math.exp(min(2., references[i].item() - s.objective))
                minima[graph_id] = min(minima.get(graph_id, math.inf), v)
            values.append(v)
        if len(minima) != len(set(ids)):
            raise FloatingPointError("Every DiOpt candidate and the lookup design failed for one instance")
        # Failed physical solves rank below every finite candidate and cannot poison the qadv mean.
        floors = {i: v-max(1., abs(v)) for i,v in minima.items()}
        q = actions.new_tensor([v if v is not None else floors[i] for v,i in zip(values, ids)])[:, None]
        return (q, full) if return_com else q

    def _eval_func_eval(self, states, completed, is_complete):
        if not is_complete:
            raise ValueError("Expected completed transport designs for lookup table verification")
        result = []
        for condition, row in zip(states, completed):
            i = self.training_indices[condition.detach().cpu().contiguous().numpy().tobytes()]
            p = self.problems[i]
            result.append(author_eval_score(p.score(row[:p.m])))
            self.calls += 1
        return states.new_tensor(result)[:, None]

    def supervised_step(self, indices):
        loss = self.trainer.actor.loss(self.labels[indices], self.trainX[indices])
        self.trainer.actor_optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.trainer.actor.parameters(), self.trainer.ac_grad_norm,
                                       error_if_nonfinite=True)
        self.trainer.actor_optimizer.step()
        return loss.item()

    def bootstrap_step(self, indices):
        return self.trainer.train(self.trainX[indices], self.labels[indices], self.references[indices],
                                  idx=indices, extra=True, extra2=False)
