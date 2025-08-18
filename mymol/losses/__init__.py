# Import native PyTorch loss (no external dependencies)
from .unimol_pytorch_native import UniMolLoss, UniMolLoss2D, UniMolLoss3D, UnicoreLoss, create_loss

# Other loss functions
from .reg_loss import FinetuneSmoothMAELoss, FinetuneMSELoss
from .cross_entropy import FinetuneCrossEntropyLoss, MultiTaskBCELoss
from .conf_gen import MolConfGLoss

# Legacy model imports for backward compatibility (commented out by default)
# from .unimol import UnicoreLoss, UniMolLoss
# from .unimol_2donly import UniMolLoss2D
# from .unimol_3donly import UniMolLoss3D