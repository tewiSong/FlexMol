# from pathlib import Path
# import importlib

# # automatically import any Python files in the criterions/ directory
# for file in sorted(Path(__file__).parent.glob("*.py")):
#     if not file.name.startswith("_"):
#         importlib.import_module("unimol.losses." + file.name[:-3])
from .unimol import UnicoreLoss, UniMolLoss
from .reg_loss import FinetuneSmoothMAELoss, FinetuneMSELoss
from .cross_entropy import FinetuneCrossEntropyLoss, MultiTaskBCELoss
from .conf_gen import MolConfGLoss
from .unimol_3donly import UniMolLoss3D
# from .unimol_2donly import UniMolLoss2D
from .unimol_2donly_noaligh import UniMolLoss2D