import torch
import torch.nn as nn

from pidsmaker.utils.utils import compute_class_weights


class EdgeTypePrediction(nn.Module):
    def __init__(self, decoder, loss_fn, balanced_loss, edge_type_dim, class_weights=None):
        super(EdgeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.balanced_loss = balanced_loss
        self.edge_type_dim = edge_type_dim
        if class_weights is not None:
            self.register_buffer("manual_class_weights", class_weights)
        else:
            self.register_buffer("manual_class_weights", torch.tensor([], dtype=torch.float))

    def forward(self, h_src, h_dst, edge_type, inference, **kwargs):
        h = self.decoder(h_src=h_src, h_dst=h_dst)

        if self.manual_class_weights.numel() > 0:
            class_weights = self.manual_class_weights
        elif self.balanced_loss:
            class_weights = compute_class_weights(edge_type, num_classes=self.edge_type_dim)
        else:
            class_weights = None

        edge_type_classes = edge_type.argmax(dim=1)
        loss = self.loss_fn(h, edge_type_classes, inference=inference, weight=class_weights)
        return {"loss": loss}
