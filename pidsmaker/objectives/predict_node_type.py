import torch
import torch.nn as nn
import torch.nn.functional as F

from pidsmaker.utils.utils import compute_class_weights


class NodeTypePrediction(nn.Module):
    def __init__(self, decoder, loss_fn, balanced_loss, node_type_dim, class_weights=None):
        super(NodeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.balanced_loss = balanced_loss
        self.node_type_dim = node_type_dim
        if class_weights is not None:
            self.register_buffer("manual_class_weights", class_weights)
        else:
            self.register_buffer("manual_class_weights", torch.tensor([], dtype=torch.float))

    def forward(self, h, node_type, inference, **kwargs):
        h_hat = self.decoder(h)

        if self.manual_class_weights.numel() > 0:
            class_weights = self.manual_class_weights
        elif self.balanced_loss:
            class_weights = compute_class_weights(node_type, num_classes=self.node_type_dim)
        else:
            class_weights = None

        node_type_classes = node_type.argmax(dim=1)
        loss = self.loss_fn(h_hat, node_type_classes, inference=inference, weight=class_weights)
        return {"loss": loss, "out": F.log_softmax(h, dim=1)}
