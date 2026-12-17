"""Generate the BlazeFace session-runner contract fixture.

`face_detect_contract.onnx` is a weight-free two-output graph: input
1x3x128x128, regressor [1,896,16] and classifier [1,896,1] constants that fire
anchor 0 like the synthetic-head PHPT. It lets the session-level `detectFaces`
orchestration round-trip through the core ABI without trained weights.
Regenerate with:  python3 tests/fixtures/gen_face_detect_contract.py
"""

import onnx
import numpy as np
from onnx import TensorProto, helper

ANCHORS = 896
STRIDE = 16

reg = np.zeros((ANCHORS, STRIDE), dtype=np.float32)
cls = np.full((ANCHORS, 1), 0.1, dtype=np.float32)

# Anchor 0: 40x40 box, six keypoint offsets (same as the synthetic-head PHPT).
reg[0, 2] = 40.0  # width
reg[0, 3] = 40.0  # height
reg[0, 4] = -2.0  # left_eye x
reg[0, 5] = -1.0  # left_eye y
reg[0, 6] = 2.0  # right_eye x
reg[0, 7] = -1.0  # right_eye y
reg[0, 8] = 0.0  # nose x
reg[0, 9] = 1.0  # nose y
reg[0, 10] = 0.0  # mouth x
reg[0, 11] = 3.0  # mouth y
reg[0, 12] = -4.0  # left_ear x
reg[0, 13] = 1.0  # left_ear y
reg[0, 14] = 4.0  # right_ear x
reg[0, 15] = 1.0  # right_ear y
cls[0, 0] = 0.9

input = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 128, 128])
reg_out = helper.make_tensor_value_info("regressors", TensorProto.FLOAT, [1, ANCHORS, STRIDE])
cls_out = helper.make_tensor_value_info("classifiers", TensorProto.FLOAT, [1, ANCHORS, 1])

reg_init = helper.make_tensor("reg_data", TensorProto.FLOAT, reg.shape, reg.tobytes(), raw=True)
cls_init = helper.make_tensor("cls_data", TensorProto.FLOAT, cls.shape, cls.tobytes(), raw=True)

nodes = [
    helper.make_node("Identity", ["reg_data"], ["regressors"]),
    helper.make_node("Identity", ["cls_data"], ["classifiers"]),
]

graph = helper.make_graph(
    nodes, "face_detect_contract", [input], [reg_out, cls_out], [reg_init, cls_init]
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "tests/fixtures/face_detect_contract.onnx")
print("wrote tests/fixtures/face_detect_contract.onnx")
