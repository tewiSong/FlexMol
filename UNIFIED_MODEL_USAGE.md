# Unified UniMol Model Usage Guide

## Overview

The unified model system allows you to use a single model class for all UniMol variants instead of manually switching between different model files. The system automatically configures the model based on the `model_mode` parameter.

## Model Modes

The unified model supports four modes:

1. **`pretrain_2d3d`** - Multi-modal pretraining (original unimol.py)
2. **`pretrain_2d_only`** - 2D-only pretraining (unimol_pretrain_2donly.py) 
3. **`pretrain_3d_only`** - 3D-only pretraining (unimol_pretrain_3donly.py)
4. **`finetune`** - Finetuning with decoder (unimol_finetune_decoder_tf.py)

## Usage

### Training Scripts

The training scripts have been updated to automatically set the correct model mode:

```bash
# Stage 1: Multi-modal pretraining
python mymol/run_pcqm/pl_train.py

# Stage 2a: 2D-only pretraining  
python mymol/only2d/pl_train.py

# Stage 2b: 3D-only pretraining
python mymol/only3d/pl_train.py

# Finetuning
python mymol/finetune/pl_finetune.py
```

### Manual Model Creation

```python
from mymol.models import UniMolModel, create_model
from unicore.data import Dictionary

# Method 1: Direct creation with mode in args
class Args:
    model_mode = "pretrain_2d_only"  # or other modes
    # ... other args

dictionary = Dictionary.load("path/to/dict.txt")
model = UniMolModel(args, dictionary)

# Method 2: Using create_model helper
model = create_model(args, dictionary, model_mode="pretrain_2d_only")
```

### Legacy Mode (if needed)

If you need to use the original separate model files:

```python
from mymol.models import get_model_class

ModelClass = get_model_class("pretrain_2d_only", legacy_mode=True)
model = ModelClass(args, dictionary)
```

## Key Changes

### No More Manual Import Switching

**Before** (in `mymol/models/__init__.py`):
```python
# from .unimol import UniMolModel
# from .unimol_finetune_decoder_tf import UniMolModel
from .unimol_pretrain_2donly import UniMolModel  # Manual switching needed
# from .unimol_pretrain_3donly import UniMolModel
```

**After**:
```python
from .unimol_unified_standalone import UniMolModel  # Single import, mode-controlled
```

### Training Script Changes

Each training script now automatically sets the correct model mode:

```python
# In mymol/run_pcqm/pl_train.py
cfg.pretrain_args.model_mode = "pretrain_2d3d"
my_model = UniMolModel(cfg.pretrain_args, dictionary)

# In mymol/only2d/pl_train.py  
cfg.pretrain_2d_args.model_mode = "pretrain_2d_only"
my_model = UniMolModel(cfg.pretrain_2d_args, dictionary)

# In mymol/only3d/pl_train.py
cfg.pretrain_3d_args.model_mode = "pretrain_3d_only"
my_model = UniMolModel(cfg.pretrain_3d_args, dictionary)

# In mymol/finetune/pl_finetune.py
cfg.finetune_args.model_mode = "finetune"
my_model = UniMolModel(cfg.finetune_args, dictionary)
```

## Model Architecture

The unified model automatically configures its components based on the mode:

- **Embeddings**: 2D-only, 3D-only, or both
- **Encoder**: Always present
- **Decoder**: Only for multi-modal and finetune modes
- **Prediction heads**: Mode-appropriate heads (LM, distance, STP)

## Benefits

1. **No manual switching**: Model mode is controlled by parameters
2. **Single codebase**: All variants in one file
3. **Backward compatibility**: Legacy imports still work
4. **Easy experimentation**: Change mode with one parameter
5. **Consistent interface**: Same API across all modes

## File Structure

```
mymol/models/
├── __init__.py                        # Updated imports with unified model
├── unimol_unified_standalone.py       # Main unified model (recommended)
├── unimol_unified.py                  # Alternative with external deps
├── unimol.py                         # Legacy: multi-modal pretraining
├── unimol_finetune_decoder_tf.py     # Legacy: finetuning
├── unimol_pretrain_2donly.py         # Legacy: 2D-only pretraining  
├── unimol_pretrain_3donly.py         # Legacy: 3D-only pretraining
└── transformer_*.py                  # Transformer components
```

## Testing

To verify the unified model works:

```bash
python -c "
from mymol.models import UniMolModel
print('✓ Unified model imported successfully')
"
```

## Troubleshooting

1. **Import errors**: The system falls back to legacy imports if the unified model fails
2. **Missing dependencies**: Use `unimol_unified_standalone.py` which is self-contained
3. **Legacy compatibility**: Old training scripts still work with minimal changes

## Migration Guide

To migrate existing code:

1. **Training scripts**: Add one line to set `model_mode` before model creation
2. **Custom scripts**: Use `create_model()` function or set `args.model_mode`
3. **No changes needed**: For basic model usage, the API remains the same