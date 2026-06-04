import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
import numpy as np
import cv2

class BrainTumorModel(nn.Module):
    """
    ResNet18-based transfer learning model for brain tumor detection.
    It can be configured for binary or multiclass classification.
    """
    def __init__(self, num_classes=1, pretrained=True):
        super(BrainTumorModel, self).__init__()
        # Load ResNet18
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            self.resnet = models.resnet18(weights=weights)
        else:
            self.resnet = models.resnet18(weights=None)
            
        # Customize classifier head
        # ResNet18 fc input size is 512
        in_features = self.resnet.fc.in_features
        
        # We replace fc with a custom classification head
        self.resnet.fc = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.resnet(x)

    def get_target_layer(self):
        """
        Returns the last convolutional layer of ResNet18 for Grad-CAM.
        """
        return self.resnet.layer4[-1].conv2


class GradCAM:
    """
    Custom implementation of Gradient-weighted Class Activation Mapping (Grad-CAM).
    Uses tensor hooks for compatibility and robustness.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        
        # Register the forward hook
        self.forward_hook = self.target_layer.register_forward_hook(self._forward_hook_fn)

    def _forward_hook_fn(self, module, input, output):
        self.activations = output
        # Register tensor hook to capture gradients only if output requires grad
        if output.requires_grad:
            def backward_hook_fn(grad):
                self.gradients = grad
            output.register_hook(backward_hook_fn)

    def generate_heatmap(self, input_tensor, class_idx=None):
        """
        Generates Grad-CAM heatmap for the given input tensor.
        """
        self.model.eval()
        # Enable gradient calculation
        with torch.enable_grad():
            output = self.model(input_tensor)
            
            if class_idx is None:
                # Binary classification logic: output is [1, 1] logit
                score = output[0, 0]
            else:
                score = output[0, class_idx]
                
            self.model.zero_grad()
            score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations were not captured. Make sure target_layer is correct.")

        # Get weights by pooling gradients spatially
        gradients = self.gradients.detach().cpu()
        activations = self.activations.detach().cpu()

        # weights shape: [Batch, Channels, 1, 1]
        weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
        
        # Weighted combination of activation maps
        # cam shape: [Batch, H, W]
        cam = torch.sum(weights * activations, dim=1)
        
        # Apply ReLU to focus only on features that positively contribute to the class
        cam = F.relu(cam)
        
        # Remove batch dim
        cam = cam[0].numpy()
        
        # Normalize between 0 and 1
        if cam.max() > 0:
            cam = cam / cam.max()
            
        return cam

    def apply_heatmap(self, heatmap, original_img_path_or_arr, alpha=0.5):
        """
        Overlay the heatmap on the original image.
        original_img_path_or_arr can be a path string or a numpy BGR image.
        """
        if isinstance(original_img_path_or_arr, str):
            img = cv2.imread(original_img_path_or_arr)
        else:
            img = original_img_path_or_arr.copy()
            
        if img is None:
            raise FileNotFoundError("Original image could not be loaded.")
            
        h, w, _ = img.shape
        
        # Resize heatmap to match original image size
        heatmap_resized = cv2.resize(heatmap, (w, h))
        
        # Convert to 8-bit image (0-255)
        heatmap_255 = np.uint8(255 * heatmap_resized)
        
        # Apply JET colormap
        heatmap_colored = cv2.applyColorMap(heatmap_255, cv2.COLORMAP_JET)
        
        # Superimpose heatmap onto the original image
        overlay = cv2.addWeighted(img, 1 - alpha, heatmap_colored, alpha, 0)
        
        return overlay, heatmap_colored

    def remove_hooks(self):
        """
        Remove registered hooks to prevent memory leaks.
        """
        self.forward_hook.remove()
