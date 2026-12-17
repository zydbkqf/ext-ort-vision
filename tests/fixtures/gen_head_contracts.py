"""Generate weight-free contract graphs for the backlog head session runners.

Each graph is a constant Identity over a placeholder image input, so the
``predict`` / ``detectQuadSession`` / ``detectMaskSession`` / ``detectSession`` /
``segmentSession`` runners can round-trip through the real core ABI session and
feed the existing head decoder without trained weights. Mirrors the precedent
set by ``gen_embed_mean.py`` and ``gen_face_detect_contract.py``.

Regenerate with:  python3 tests/fixtures/gen_head_contracts.py
"""

import onnx
import numpy as np
from onnx import TensorProto, helper

FIXTURE = "tests/fixtures"


def const(name, array):
    return helper.make_tensor(name, TensorProto.FLOAT, array.shape,
                              array.tobytes(), raw=True)


def graph(model_name, input_shape, outputs):
    """outputs: list of (out_name, value_ndarray, value_name)."""
    input_info = helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                                list(input_shape))
    out_infos = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, list(arr.shape))
        for name, arr, _ in outputs
    ]
    inits = [const(vname, arr) for _, arr, vname in outputs]
    nodes = [
        helper.make_node("Identity", [vname], [out_name])
        for out_name, _, vname in outputs
    ]
    g = helper.make_graph(nodes, model_name, [input_info], out_infos, inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(m)
    return m


# Classifier: [1, 3] logits, top-1 index 1 (score 0.9, softmax=false).
cls = np.array([[0.2, 0.9, -0.1]], dtype=np.float32)
onnx.save(graph("classifier_contract", [1, 3, 224, 224],
                [("logits", cls, "cls_data")]),
          f"{FIXTURE}/classifier_contract.onnx")

# Document quad: TL, TR, BR, BL normalized corners over a 128 model.
quad = np.array([[0.1, 0.1, 0.9, 0.1, 0.9, 0.9, 0.1, 0.9]],
                dtype=np.float32)
onnx.save(graph("document_quad_contract", [1, 3, 128, 128],
                [("corners", quad, "quad_data")]),
          f"{FIXTURE}/document_quad_contract.onnx")

# Document mask: 10x10 foreground block rows/cols 2..7, channel 0.
mask = np.zeros((1, 1, 10, 10), dtype=np.float32)
mask[0, 0, 2:8, 2:8] = 1.0
onnx.save(graph("document_mask_contract", [1, 3, 128, 128],
                [("mask", mask, "mask_data")]),
          f"{FIXTURE}/document_mask_contract.onnx")

# MoveNet: 17 joints (y, x, score), all visible at 0.5, 0.5, 0.9.
pose = np.full((1, 17, 3), 0.5, dtype=np.float32)
pose[..., 2] = 0.9
onnx.save(graph("pose_contract", [1, 3, 192, 192],
                [("keypoints", pose, "pose_data")]),
          f"{FIXTURE}/pose_contract.onnx")

# YOLOv8-seg: predictions [1, 4+1+32, 2], prototypes [1, 32, 4, 4].
coeffs = 32
channels = 4 + 1 + coeffs
anchors = 2
pred = np.zeros((1, channels, anchors), dtype=np.float32)
# Anchor 0: 100x100 box centered 320,320, class 0 score 0.9, unit coeffs.
pred[0, 0, 0] = 320.0
pred[0, 1, 0] = 320.0
pred[0, 2, 0] = 100.0
pred[0, 3, 0] = 100.0
pred[0, 4, 0] = 0.9
pred[0, 5:5 + coeffs, 0] = 1.0
# Anchor 1: below score threshold.
pred[0, 0, 1] = 320.0
pred[0, 1, 1] = 320.0
pred[0, 2, 1] = 80.0
pred[0, 3, 1] = 80.0
pred[0, 4, 1] = 0.05
proto = np.zeros((1, coeffs, 4, 4), dtype=np.float32)
onnx.save(graph("segmenter_contract", [1, 3, 640, 640],
                [("predictions", pred, "pred_data"),
                 ("prototypes", proto, "proto_data")]),
          f"{FIXTURE}/segmenter_contract.onnx")

# OCR recognition: CTC head [1, T=4, C=4] over charset ['a','b']
# (blank=0, a=1, b=2, trailing space=3).  Probability rows, decoded "ab".
rec = np.full((1, 4, 4), 0.05, dtype=np.float32)
rec[0, 0, 0] = 0.9   # blank
rec[0, 1, 1] = 0.9   # a
rec[0, 2, 2] = 0.9   # b
rec[0, 3, 0] = 0.9   # blank
onnx.save(graph("ocr_rec_contract", [1, 3, 48, 320],
                [("logits", rec, "rec_data")]),
          f"{FIXTURE}/ocr_rec_contract.onnx")

# OCR angle classifier: [1, 2] logits, argmax 1 (180) when eligible.
cls = np.array([[-1.0, 2.0]], dtype=np.float32)
onnx.save(graph("ocr_cls_contract", [1, 3, 48, 196],
                [("logits", cls, "cls_data")]),
          f"{FIXTURE}/ocr_cls_contract.onnx")

print("wrote classifier/document-quad/document-mask/pose/segmenter/ocr contracts")
