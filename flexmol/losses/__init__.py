# Import native PyTorch loss (no external dependencies)
from .flexmol_loss import FlexMolLoss, FlexMolLoss2D, FlexMolLoss3D, UnicoreLoss, create_loss

# Other loss functions
from .reg_loss import FinetuneSmoothMAELoss, FinetuneMSELoss
from .cross_entropy import FinetuneCrossEntropyLoss, MultiTaskBCELoss
from .conf_gen import MolConfGLoss

# Legacy model imports for backward compatibility (commented out by default)
# from .unimol import UnicoreLoss, FlexMolLoss
# from .unimol_2donly import FlexMolLoss2D
# from .unimol_3donly import FlexMolLoss3D