import torch.nn as nn

from pidsmaker.utils.utils import compute_class_weights
from pidsmaker.utils.utils import get_naturalness_weights
import wandb
class EdgeTypePrediction(nn.Module):
    def __init__(self, decoder, loss_fn, loss_fn_weights_type, edge_type_dim, dataset_name):
        super(EdgeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.loss_fn_weights_type = loss_fn_weights_type
        self.edge_type_dim = edge_type_dim
        self.dataset_name = dataset_name
    def forward(self, h_src, h_dst, edge_type, inference, **kwargs):
        h = self.decoder(h_src=h_src, h_dst=h_dst)

        if self.loss_fn_weights_type == "balanced":
            class_weights = compute_class_weights(edge_type, num_classes=self.edge_type_dim)
        elif self.loss_fn_weights_type == "naturalness":
            class_weights = get_naturalness_weights(dataset_name=self.dataset_name)
        else:
            class_weights = None
        edge_type_classes = edge_type.argmax(dim=1)
        loss = self.loss_fn(h, edge_type_classes, inference=inference, class_weights=class_weights)
        return {"loss": loss}
