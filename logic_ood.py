"""``LogicOOD`` -- the hard knowledge-base gate.

One detector: it takes the per-attribute predictions and asks whether the
symbolic constraints accept them. `TrafficSignMLN` in ``mln.py`` is the soft
counterpart, and the *scoring* side of every detector (AUROC, FPR95, the
Mahalanobis and MLN-OOD combinations) lives in ``eval_core/detectors.py``.

It works on precomputed head logits only; it never calls a network.
"""
import torch


class LogicOOD:
    def __init__(self, class_to_shape: dict, class_to_color: dict | None = None):
        self.class_to_shape = class_to_shape
        self.class_to_color = class_to_color

    @torch.no_grad()
    def consistent_logits(self, logits_dict):
        labels = logits_dict["label"].max(dim=1).indices
        shape = torch.tensor([self.class_to_shape[c.item()] for c in labels])
        shape_hat = logits_dict["shape"].max(dim=1).indices.cpu()

        consistent = (shape_hat == shape)

        if self.class_to_color is not None and "color" in logits_dict:
            color = torch.tensor([self.class_to_color[c.item()] for c in labels])
            color_hat = logits_dict["color"].max(dim=1).indices.cpu()
            consistent = consistent & (color == color_hat)

        return consistent

    def predict_logits(self, logits_dict):
        consistent = self.consistent_logits(logits_dict)

        values = []

        for key, value in logits_dict.items():
            conf = value.softmax(dim=1).max(dim=1).values.cpu()
            values.append(conf)

        scores = torch.stack(values, dim=1).mean(dim=1)
        return -scores * consistent.float()
