import torch
import torch.nn as nn

from pidsmaker.utils.utils import compute_class_weights
from pidsmaker.utils.utils import get_naturalness_weights
from pidsmaker.utils.utils import get_random_weights
import wandb
import logging

logger = logging.getLogger(__name__)

class EdgeTypePrediction(nn.Module):
    def __init__(self, decoder, loss_fn, loss_fn_weights_type, edge_type_dim, dataset_name, scale_factor: float = 1.0):
        super(EdgeTypePrediction, self).__init__()
        self.decoder = decoder
        self.loss_fn = loss_fn
        self.loss_fn_weights_type = loss_fn_weights_type
        self.edge_type_dim = edge_type_dim
        self.dataset_name = dataset_name
        self._forward_count = 0  # Counter to limit logging frequency
        self.scale_factor = scale_factor
        
    def forward(self, h_src, h_dst, edge_type, inference, **kwargs):
        h = self.decoder(h_src=h_src, h_dst=h_dst)

        if self.loss_fn_weights_type == "balanced":
            class_weights = compute_class_weights(edge_type, num_classes=self.edge_type_dim)
        elif self.loss_fn_weights_type == "naturalness":
            class_weights = get_naturalness_weights(dataset_name=self.dataset_name, scale_factor=self.scale_factor)
            # Ensure class_weights are on the same device as edge_type
            if isinstance(class_weights, torch.Tensor):
                class_weights = class_weights.to(edge_type.device)
        elif self.loss_fn_weights_type == "random":
            class_weights = get_random_weights(num_classes=self.edge_type_dim, device=edge_type.device)
        else:
            class_weights = None
        
        # Log class_weights for debugging (only during training, limit frequency)
        if not inference and (self._forward_count < 5 or self._forward_count % 100 == 0):
            if class_weights is not None:
                if isinstance(class_weights, torch.Tensor):
                    class_weights_np = class_weights.detach().cpu().numpy()
                    logger.debug(
                        f"[predict_edge_type] Forward #{self._forward_count} | "
                        f"weights_type={self.loss_fn_weights_type} | "
                        f"class_weights={class_weights_np} | "
                        f"shape={class_weights.shape} | "
                        f"min={class_weights_np.min():.4f} | "
                        f"max={class_weights_np.max():.4f} | "
                        f"mean={class_weights_np.mean():.4f}"
                    )
                else:
                    logger.debug(
                        f"[predict_edge_type] Forward #{self._forward_count} | "
                        f"weights_type={self.loss_fn_weights_type} | "
                        f"class_weights={class_weights} (non-tensor)"
                    )
            else:
                logger.debug(
                    f"[predict_edge_type] Forward #{self._forward_count} | "
                    f"weights_type={self.loss_fn_weights_type} | "
                    f"class_weights=None"
                )
        
        self._forward_count += 1
        
        edge_type_classes = edge_type.argmax(dim=1)
        loss = self.loss_fn(h, edge_type_classes, inference=inference, weight=class_weights)
        return {"loss": loss}
