
import os
import importlib

# Import native PyTorch model (no external dependencies) - import first to avoid unicore deps
from .unimol_pytorch_native import UniMolModel

# Try importing transformer components, fallback to native implementations
try:
    from .transformer_encoder_with_pair import TransformerEncoderWithPair
    from .transformer_decoder_with_pair import TransformerDecoderWithPair
    from .transformer_decoder_layer import TransformerDecoderLayer
    from .transformer_encoder_layer import TransformerEncoderLayer
except ImportError:
    # Use components from native implementation
    from .unimol_pytorch_native import (
        TransformerEncoderWithPair,
        TransformerDecoderWithPair, 
        TransformerDecoderLayer,
        TransformerEncoderLayer
    )

# Legacy model imports for backward compatibility (commented out by default)
# from .unimol_origin import UniMolModel
# from .unimol import UniMolModel  
# from .unimol_finetune_decoder_tf import UniMolModel
# from .conf_gen import UnimolConfGModel
# from .unimol_pretrain_3donly import UniMolModel
# from .unimol_pretrain_2donly import UniMolModel


def get_model_class(model_mode="pretrain_2d3d", legacy_mode=False):
    """
    Get the appropriate model class based on mode.
    
    Args:
        model_mode: str, one of ["pretrain_2d3d", "pretrain_2d_only", "pretrain_3d_only", "finetune"]
        legacy_mode: bool, deprecated - all modes now use unified model
    
    Returns:
        Model class
    """
    # Legacy mode is deprecated - always use unified model
    if legacy_mode:
        print("Warning: legacy_mode is deprecated. Using unified model instead.")
    
    # Always use unified model
    return UniMolModel


def create_model(args, dictionary, model_mode=None):
    """
    Create model instance with specified mode.
    
    Args:
        args: model arguments
        dictionary: vocabulary dictionary
        model_mode: str, model mode (overrides args.model_mode if provided)
    
    Returns:
        Model instance
    """
    # Set model mode in args if provided
    if model_mode is not None:
        args.model_mode = model_mode
    elif not hasattr(args, 'model_mode'):
        args.model_mode = "pretrain_2d3d"  # default
    
    # Get model class and create instance
    ModelClass = get_model_class(args.model_mode, legacy_mode=False)
    return ModelClass(args, dictionary)


# Backward compatibility: still export UniMolModel as default
__all__ = [
    'UniMolModel',
    'TransformerEncoderWithPair', 
    'TransformerDecoderWithPair',
    'TransformerDecoderLayer',
    'TransformerEncoderLayer',
    'get_model_class',
    'create_model'
]
