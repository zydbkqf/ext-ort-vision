"""Generate the embed/recognize session contract fixture.

`embed_mean.onnx` is a weight-free ReduceMean graph that mirrors a global-average
pool head: input 1x3x112x112, output 1x3x1x1. It lets the embed/recognize
orchestration run a real core ABI session round-trip without trained weights.
Regenerate with:  python3 tests/fixtures/gen_embed_mean.py
"""

import onnx
from onnx import TensorProto, helper

X = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 112, 112])
Y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 1, 1])

node = helper.make_node(
    "ReduceMean", ["input"], ["output"], axes=[2, 3], keepdims=1
)

graph = helper.make_graph([node], "embed_mean", [X], [Y])
model = helper.make_model(
    graph, opset_imports=[helper.make_opsetid("", 13)]
)
onnx.checker.check_model(model)
onnx.save(model, "tests/fixtures/embed_mean.onnx")
print("wrote tests/fixtures/embed_mean.onnx")
