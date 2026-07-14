import os
import sys

sys.path.insert(0, '.')

import torch

from bpm.model.PCBModel import PCBModel
from bpm.utils.utils import load_state_dict

# These must match the values used when the checkpoint was trained
# (see script/experiment/train_pcb.py argparse defaults / your training
# command). Adjust NUM_CLASSES for your dataset (e.g. 751 IDs in the
# Market1501 trainval split).
NUM_CLASSES = 751
LAST_CONV_STRIDE = 1
LAST_CONV_DILATION = 1
NUM_STRIPES = 6
LOCAL_CONV_OUT_CHANNELS = 256

# Path to the ckpt.pth produced by train_pcb.py's save_ckpt() (replace with
# your checkpoint file path).
checkpoint_path = '/home/arsenalducvy/Desktop/training_output/market1501/ckpt.pth'

# Build the model in feature-extraction mode. With num_classes=0, PCBModel
# does not create the classification head (fc_list), and forward() returns
# only the per-stripe feature list used at retrieval time.
model = PCBModel(
    last_conv_stride=LAST_CONV_STRIDE,
    last_conv_dilation=LAST_CONV_DILATION,
    num_stripes=NUM_STRIPES,
    local_conv_out_channels=LOCAL_CONV_OUT_CHANNELS,
    num_classes=0,
)

if os.path.isfile(checkpoint_path):
    print(f"=> Loading checkpoint '{checkpoint_path}'")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # train_pcb.py's save_ckpt() saves dict(state_dicts=[model_sd, optim_sd],
    # ep=..., scores=...). Fall back to treating the file as a bare state_dict
    # (e.g. a downloaded model_weight.pth) if that key isn't present.
    if isinstance(checkpoint, dict) and 'state_dicts' in checkpoint:
        state_dict = checkpoint['state_dicts'][0]
    elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint

    # load_state_dict() (from bpm.utils.utils) copies only parameter names
    # that exist in both dicts, so the discarded classification head
    # (fc_list.*) in the checkpoint is safely skipped.
    load_state_dict(model, state_dict)
    print(f"=> Loaded weights from '{checkpoint_path}'")
else:
    raise FileNotFoundError(f"No checkpoint found at '{checkpoint_path}'")

model.eval()

# Default input size used throughout this project (see README / the
# --resize_h_w training argument): h x w = 384 x 128.
example_input = torch.randn(1, 3, 384, 128)

onnx_path = "resnet50_model.onnx"
torch.onnx.export(
    model,                       # The model being exported
    example_input,               # A sample input tensor
    onnx_path,                   # Output ONNX file path
    export_params=True,         # Store the trained parameter weights inside the model file
    opset_version=11,           # ONNX opset version (change if needed)
    do_constant_folding=True,   # Whether to execute constant folding for optimization
    input_names=['input'],
    output_names=[f'stripe_{i}_feat' for i in range(NUM_STRIPES)],
    dynamic_axes={'input': {0: 'batch_size'}},
)

print(f"Model successfully converted to ONNX and saved at {onnx_path}")
