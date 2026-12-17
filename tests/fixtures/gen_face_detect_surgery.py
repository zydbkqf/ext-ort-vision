"""Surgery the third-party Barracuda-split BlazeFace ONNX into the decoder head
layout.

The reachable trained detector comes from the npm package
`jp.keijiro.mediapipe.blazeface@1.2.0` (a Barracuda conversion of the
PINTO0309 MediaPipe BlazeFace front model).  Its original graph:

  input NHWC [1, 128, 128, 3]
  cls [1, 512, 1], cls [1, 384, 1]
  reg [1, 512, 16], reg [1, 384, 16]

After surgery it matches the `detectFaces` runner:

  input NCHW [1, 3, 128, 128] (letterboxRgb layout, 0..1)
  regressors [1, 896, 16], classifiers [1, 896, 1]

The 512 branch is the 16x16 grid with two anchors per cell; the 384 branch is
the single 8x8 grid with six anchors per cell (anchor order is the decoder's
responsibility).  The source weight is third-party and stays gitignored.

Regenerate with the original ONNX path as argv[1] (or ORT_VISION_FACE_DETECT_SOURCE):

  python3 tests/fixtures/gen_face_detect_surgery.py /path/to/face_detection_front_128x128_barracuda.onnx
"""

import os
import sys

import onnx
from onnx import TensorProto, helper

DST = "tests/fixtures/face_detect.onnx"
SRC = sys.argv[1] if len(sys.argv) > 1 else os.environ.get(
    "ORT_VISION_FACE_DETECT_SOURCE", ""
)
if not SRC:
    sys.exit("source Barracuda ONNX path required (argv[1] or env)")

m = onnx.load(SRC)
g = m.graph

# New NCHW input, transposed to the NHWC the original graph consumes.
nchw = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 128, 128])
nhwc = "input_nhwc"
transpose = helper.make_node(
    "Transpose", ["input"], [nhwc], perm=[0, 2, 3, 1]
)

entry_input = "input:0"
for node in g.node:
    for j, inp in enumerate(node.input):
        if inp == entry_input:
            node.input[j] = nhwc

g.input.remove(g.input[0])
g.input.append(nchw)

# Concatenate the two reg branches (512 + 384) and the two cls branches.
reg = helper.make_node(
    "Concat", ["Identity_2:0", "Identity_3:0"], ["regressors"], axis=1
)
cls = helper.make_node(
    "Concat", ["Identity:0", "Identity_1:0"], ["classifiers"], axis=1
)
g.node.insert(0, transpose)
g.node.append(reg)
g.node.append(cls)

del g.output[:]
g.output.append(helper.make_tensor_value_info("regressors", TensorProto.FLOAT, [1, 896, 16]))
g.output.append(helper.make_tensor_value_info("classifiers", TensorProto.FLOAT, [1, 896, 1]))

onnx.checker.check_model(m)
onnx.save(m, DST)
print("wrote", DST)
