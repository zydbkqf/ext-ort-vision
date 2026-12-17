# Vision decode fixtures

这些是提交在仓库里的确定性测试数据，PHPT 只读取本地文件，不会下载图片。

| 文件 | 用途 |
| --- | --- |
| `rgb.jpg` | 2×2 sRGB JPEG，基本 RGB 解码路径 |
| `gray.jpg` | 2×2 灰度 JPEG，解码后复制为三通道 RGB |
| `gray.png` | 2×2 16-bit 灰度 PNG；v1 取高 8 位（解码值 18） |
| `gray16-ramp.png` | 1×14 16-bit 灰度斜坡，含 `>>8` 桶边界探针；8-bit 输出锁定在 `008-png-16bit.phpt` |
| `palette.png` | 2×2 调色板 PNG，展开为 RGB `(200,100,50)` |
| `rgba.png` | 2×2 RGBA；半透明红、不透明蓝、全透明黑，按黑底合成 |
| `exif-orientation.jpg` | 4×2 灰度 JPEG，EXIF Orientation 6，解码后为 2×4 |
| `exif-orientation.png` | 4×2 RGB PNG，eXIf chunk Orientation 6，解码后为 2×4 |
| `odd-size.png` | 37×29 RGB PNG，非整数 letterbox scale 的几何回归探针 |
| `resize-ramp.png` / `resize-ramp.ref.3x4.bin` | 5×5 斜坡 RGB 与 OpenCV 3×4 双线性参考，020 逐像素比对 |
| `resize-blocks.png` / `resize-blocks.ref.5x5.bin` | 6×4 色块 RGB 与 OpenCV 5×5 参考，含锐边过渡 |
| `resize-ramp2.png` / `resize-ramp2.ref.4x6.bin` | 7×5 斜坡 RGB 与 OpenCV 4×6 非均匀缩放参考 |
| `resize-noise.png` / `resize-noise.ref.5x5.bin` | 确定性伪随机 6×6 噪声与 5×5 参考，覆盖高频舍入边界 |
| `resize-checker.png` / `resize-checker.ref.5x5.bin` | 8×8 棋盘格与 5×5 参考，覆盖高频交替 |
| `resize-row.png` / `resize-row.ref.5x5.bin` | 16×1 单行噪声与 5×5 参考，退化宽度边界 |
| `resize-col.png` / `resize-col.ref.5x5.bin` | 1×16 单列噪声与 5×5 参考，退化高度边界 |
| `resize-up.png` / `resize-up.ref.9x11.bin` | 4×4 噪声上采样到 9×11 参考 |
| `resize-half.png` / `resize-half.ref.7x9.bin` | 4×4 噪声到 7×9 参考，含半整数系数落点 |
| `cmyk.jpg` | CMYK JPEG，v1 明确拒绝 |
| `truncated.png` | 流被截断的 PNG，解码失败且不留下半初始化 Image |
| `interlaced.png` | 4×4 Adam7 隔行 PNG（灰度），v1 在逐行解码前明确拒绝，不生成错误像素 |
| `oversized.png` | 20000×2 调色板 PNG，触发尺寸上限拒绝 |
| `oversized-pixels.png` | 10000×7000 调色板 PNG，70MP 超 64MP 像素预算（维度仍 <16384） |
| `unsupported.bin` | GIF 魔数字节，不支持的容器格式 |
| `embed_mean.onnx` | 无权重 ReduceMean 合同图（1×3×112×112 → 1×3×1×1），供 `embed`/`recognize` 编排走真实 core ABI 会话；由 `gen_embed_mean.py` 生成 |
| `face_detect_contract.onnx` | 无权重双输出合同图（1×3×128×128 → reg `[1,896,16]` / cls `[1,896,1]`，常量点燃 anchor 0），供 `detectFaces` 会话 runner 走真实 core ABI 会话；由 `gen_face_detect_contract.py` 生成 |
| `classifier_contract.onnx` | 无权重分类合同图（1×3×224×224 → `[1,3]` 常量 logits），供 `Classifier::predict` 会话 runner；由 `gen_head_contracts.py` 生成 |
| `document_quad_contract.onnx` | 无权重角点回归合同图（1×3×128×128 → `[1,8]` 归一化四角），供 `Document::detectQuadSession`；由 `gen_head_contracts.py` 生成 |
| `document_mask_contract.onnx` | 无权重掩膜合同图（1×3×128×128 → `[1,1,10,10]` 前景块），供 `Document::detectMaskSession`；由 `gen_head_contracts.py` 生成 |
| `pose_contract.onnx` | 无权重 MoveNet 合同图（1×3×192×192 → `[1,17,3]` 关节常量），供 `Pose::detectSession`；由 `gen_head_contracts.py` 生成 |
| `segmenter_contract.onnx` | 无权重 YOLOv8-seg 双输出合同图（1×3×640×640 → predictions `[1,37,2]` / prototypes `[1,32,4,4]`），供 `Segmenter::segmentSession`；由 `gen_head_contracts.py` 生成 |
| `ocr_rec_contract.onnx` | 无权重 CTC 合同图（1×3×48×320 → `[1,4,4]`，charset `['a','b']`，解码 `ab`），供 `Ocr::recognize` 编排走真实 ABI 会话；由 `gen_head_contracts.py` 生成 |
| `ocr_cls_contract.onnx` | 无权重方向分类合同图（1×3×48×196 → `[1,2]`，argmax 1 即 180），供 `recognize` 的可选方向会话；由 `gen_head_contracts.py` 生成 |

二进制由 `generate.py` 重新生成（JPEG 与隔行 PNG 编码依赖 ImageMagick `magick`，其余 PNG/字节 fixture 用 Python `zlib`/`struct`）：

    python3 tests/fixtures/generate.py

resize 参考字节由 `gen_resize_refs.py` 用 OpenCV `INTER_LINEAR` 生成，需要 `opencv-python`，仅维护者刷新夹具时运行：

    python3 tests/fixtures/gen_resize_refs.py

`embed_mean.onnx` 由 `gen_embed_mean.py` 生成（需要 `onnx` Python 包）：

    python3 tests/fixtures/gen_embed_mean.py

`face_detect_contract.onnx` 由 `gen_face_detect_contract.py` 生成：

    python3 tests/fixtures/gen_face_detect_contract.py

`classifier/document-quad/document-mask/pose/segmenter` 五张合同图由
`gen_head_contracts.py` 一次生成（需要 `onnx` Python 包）：

    python3 tests/fixtures/gen_head_contracts.py

`face_detect.onnx` 由 `gen_face_detect_surgery.py` 手术第三方 Barracuda ONNX 生成（需要
`onnx` Python 包；源权重本地放置，不入库）：

    python3 tests/fixtures/gen_face_detect_surgery.py /path/to/face_detection_front_128x128_barracuda.onnx

EXIF 1–8 的像素方向已对照 `magick -auto-orient` 逐一校验；5/6/7/8 会交换宽高。

## 本地自然照片样本（不打包）

`sample-photo.jpg` 是 gitignore 的本地夹具，供 `014-detector-natural-photo.phpt` 在真实自然图像上验收检测链路；文件缺失时该 PHPT 自动 SKIP，不进入分发包。

- 当前本地样本来自 ultralytics 官方 `bus.jpg`（810×1080，`https://cdn.jsdelivr.net/gh/ultralytics/ultralytics@main/ultralytics/assets/bus.jpg`）。
- 该样本随 ultralytics 仓库以 AGPL-3.0 提供，本扩展为 MIT 许可，因此**不把该二进制提交进仓库**；开发者可自行放置一张有权再分发的自然照片到该路径。
- `014` 只断言不变量：原图尺寸一致、框落在图内、分数在 `[0.25, 1.0]`、至少有一个检测；不锁定具体类别、框坐标或分数（跨 ORT 版本/样本会变）。

## 真实人脸 / 向量模型（不打包）

训练权重不进仓库、不进分发包；验收 PHPT 与 dev 脚本在缺失时自动 SKIP。

- `face_rec.onnx`：OpenCV Zoo 的 SFace 人脸识别模型（int8 量化，1×3×112×112 → 1×128），
  Apache-2.0，来源 `opencv/opencv_zoo` `models/face_recognition_sface/`。该仓权重走 Git LFS，
  raw 链接只返回指针，需 `git lfs clone` 或自行放置；本地 SHA-256
  `2b0e941e6f16cc048c20aee0c8e31f569118f65d702914540f7bfdc14048d78a`。
  预处理对齐 OpenCV `FaceRecognizerSF`：5 点相似变换对齐到 112×112，RGB，喂入 raw 0..255
  float（`blobFromImage` scalefactor=1、mean=0），**不做** [-1,1] 归一化；同人余弦阈值 0.363。
- `embed_model.onnx`：OpenCV Zoo 的 YoutuReID 行人重识别向量模型（int8 量化，1×3×256×128 →
  1×768），Apache-2.0，来源 `opencv/opencv_zoo` `models/person_reid_youtureid/`，同样走 LFS；
  本地 SHA-256 `4757c4cb759b79030a9870abf29c064c2ee51e079a05700690800c81b16cf245`。
  预处理对齐 `youtureid.py`：128×256 RGB，/255 后用 ImageNet mean
  `[0.485,0.456,0.406]` / std `[0.229,0.224,0.225]`，flat 768 维 L2 归一化。
- 成对人脸样本 `face_amy1.png` / `face_amy2.png`（同一身份两视角）与 `face_bern1.png`
  （不同身份）：150×150 灰度已裁剪人脸，取自 `justadudewhohacks/face-api.js@0.22.2`
  `examples/images/`（仓库代码 MIT，样片为影视截图，底层肖像许可未单独厘清），因此随
  `sample-photo.jpg` 一样**不提交、不进包**，仅本地 `047` 阈值 PHPT 使用，缺失即 SKIP。
  SHA-256：`amy1` `a1649b290794c11f242823ede1aa73f1ce8de0710d8aaccd9b638bcb70e9793e`、
  `amy2` `ff21d25b38fd6534cb61c213652b88024446daa5bc201c106b815e19a0b7d426`、
  `bern1` `2661169d2a097cd3e6a0d0b3e2e9537d25b5bbf026588ba0cb19e0fbc8ac924a`。
  `047` 断言同人余弦 ≥ 0.363、异人余弦 < 0.363；当前为盒框回退关键点 + 灰度输入。
- `face_detect.onnx`：真实 BlazeFace 前端检测器（128×128，1×3×128×128 → reg
  `[1,896,16]` / cls `[1,896,1]`），来源 npm `jp.keijiro.mediapipe.blazeface@1.2.0`
  的 Barracuda 转换 ONNX（PINTO0309 MediaPipe BlazeFace front），第三方权重不打包、缺失即
  SKIP。本地 SHA-256 `a5e82584229df878a26cbe33b0413bbebcf4f14c0addf8bf749446445b94360d`；
  原始 Barracuda ONNX SHA-256 `d388b1cf8a5f6f1af2b3f4c14f6d0f138bab970cd618cccd12dddb7484e82e51`。
  由 `gen_face_detect_surgery.py` 把 NHWC 四路输出手术成 NCHW 双输出拼接头。
  `050` 断言检测框/6 关键点落在图内且槽位顺序正确；`051` 走检测器 5 点对齐直喂
  `recognize`，断言同人余弦 ≥ 0.363、异人余弦 < 0.363（同人 0.614、异人 0.287 / 0.236）。
- 也可用环境变量 `ORT_VISION_FACE_MODEL` / `ORT_VISION_EMBED_MODEL` 指向任意路径，运行
  dev 专用脚本 `dev/accept-embed.php`。验收断言会话可加载、向量有限且归一化、同图重复跑确定性
  一致；人脸分支另核对同图余弦高于 SFace 阈值。

## 真实 PP-OCRv4/v5/v6 权重（不打包）

训练权重与字典不进仓库、不进分发包；`052`/`053`/`054` 在夹具缺失时自动 SKIP。三组共用
样本 `ocr-sample.jpg`（323×430 JPEG，电商促销图），SHA-256
`b94c1bf68af9ceb3c550b86931d7b48d4181c26c9f5ace2492e64042f36a02ca`，本地拍摄样本、无公开下载源。

ONNX 与字典均来自 RapidAI/RapidOCR `v3.10.0` ModelScope 注册表（`default_models.yaml` 中
`model_key → model_dir + SHA256`），由 `tests/fetch-model-fixtures.sh` 按下方 SHA 校验拉取；
基础地址：`https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0`。
ONNX 模型上游为 PaddleOCR 官方模型，Apache-2.0；字典为上游字符表资源（`dict_url`，不属模型许可声明范围）。

统一契约：det 输入 `[1,3,H,W]` 动态宽高、输出 DB 概率图 `[1,1,H,W]`；rec 输入 `[1,3,48,W]`、
输出 `[1,T,C]`，CTC 字典布局 `[blank, ...dict, " "]`（`C = dict + 2`）；归一化 /255、mean/std
0.5；blank 索引 0。

- `ocr-v4/`：det 640×640，cls 196×48 角度分类器。charset 6623。
  - `det.onnx` `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9` — `onnx/PP-OCRv4/det/ch_PP-OCRv4_det_mobile.onnx`
  - `rec.onnx` `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b` — `onnx/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile.onnx`
  - `cls.onnx` `e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c` — `onnx/PP-OCRv4/cls/ch_ppocr_mobile_v2.0_cls_mobile.onnx`
  - `dict.txt` `28b2362ad4ab2dc38769aa72feb535e3a9ddb3fd2a7585a05920e6393b1dc7f7` — `paddle/PP-OCRv4/rec/ch_PP-OCRv4_rec_mobile/ppocr_keys_v1.txt`
- `ocr-v5/`：det 960×960，cls 固定 80×160。charset 18383。
  - `det.onnx` `4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae` — `onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx`
  - `rec.onnx` `5825fc7ebf84ae7a412be049820b4d86d77620f204a041697b0494669b1742c5` — `onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx`
  - `cls.onnx` `54379ae5174d026780215fc748a7f31910dee36818e63d49e17dc598ecc82df7` — `onnx/PP-OCRv5/cls/ch_PP-LCNet_x0_25_textline_ori_cls_mobile.onnx`
  - `dict.txt` `d1979e9f794c464c0d2e0b70a7fe14dd978e9dc644c0e71f14158cdf8342af1b` — `paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile/ppocrv5_dict.txt`
- `ocr-v6/`：det 480×480，tiny 档，无角度分类器。charset 6904。
  - `det.onnx` `f42c0fbd294d95eac1a550e131b277dac97462c8025fa4b6c3cec1b7894bd3d5` — `onnx/PP-OCRv6/det/PP-OCRv6_det_tiny.onnx`
  - `rec.onnx` `e16e242de5937ad92609223f19bc2aff3727ee40b095f996907c24749bad251b` — `onnx/PP-OCRv6/rec/PP-OCRv6_rec_tiny.onnx`
  - `dict.txt` `c5cbe34ef40c29c4df07ed012bf96569cb69a2d2a01a07027e9f13cb832bd9cd` — `paddle/PP-OCRv6/rec/PP-OCRv6_rec_tiny/ppocrv6_tiny_dict.txt`

`052`/`053`/`054` 断言：区域与文本框落在图内、分数有限且在 `[0,1]`、旋转仅 `0/180`、主文本行
「强力去污符合国标」被识别、同图重复跑文本确定性一致。det 输入尺寸随版本/档位不同，必须按模型
导出值传 `modelW/modelH`，不写死 640。

## Backlog 头真实权重（`real-backlog/`，本地-only、不进包）

第三方权重不进仓库、不进分发包；对应 e2e PHPT 缺失即 SKIP。经 Astrill 代理从 hf-mirror / HF
CDN 拉取，SHA-256 钉死在 `fetch-model-fixtures.sh`（已接入的）与下方记录（待对齐的）。

| 文件 | 状态 | 输入契约 | SHA-256 |
| --- | --- | --- | --- |
| `seg_yolov8n-seg.onnx` | 已验收（`061`） | NCHW float `[1,3,640,640]` → predictions `[1,ch,8400]` + prototypes `[1,32,160,160]` | `cb1e689c548b3fa019691c9c1762f38a76276981ce75d31f6c5aae396dbff78b` |
| `doc_mask_db_mobilenetv3.onnx` | 已验收（`063`） | NCHW float `[1,3,1024,1024]` → logits `[1,1,1024,1024]`；保持宽高比 letterbox、零填充，DocTR mean `[0.798,0.785,0.772]`、std `[0.264,0.2749,0.287]` | `4987e7bdea372559808bd5add85fda10e179dc639696fb489e59a197a25b4c64` |
| `pose_movenet_lightning.onnx` | 已验收（`062`） | **NHWC int32** `[1,192,192,3]`，原始 0–255（scale 1、无 mean/std；模型内部 Cast/归一化/transpose）→ `[1,1,17,3]` | `1ad4f8d6c2f776a9967db3993c9ca740bc350104f9d37c151dc183fc29a464ad` |
| `mobilenetv2.onnx` | 已验收（`064`） | NCHW float `[1,3,224,224]` → logits `[1,1001]`；/255，mean/std `[0.5,0.5,0.5]`；标签由 `mobilenetv2_config.json` 的 `id2label` 提供 | `a86af476bbfa58ec86cae5f17d3d17d88c3c2b489e8ae2bd7e02421257f14dc2` |
| `mobilenetv2_config.json` | 已验收（`064`） | 1001 行 `id2label`（索引 0 = background，1 起为 ImageNet 类别），PHPT 按数值键排序后喂给 `Classifier::predict` | `03a616e64c6ddd4c5b83a73eb7b486e5709e5cfedeff49e5acb586c19c527736` |

来源：
- seg：`https://hf-mirror.com/mobilint/YOLOv8n-seg/resolve/main/yolov8n-seg.onnx`（Ultralytics YOLOv8-seg，AGPL-3.0）。
- mask：`https://github.com/felixdittrich92/OnnxTR/releases/download/v0.2.0/db_mobilenet_v3_large-4987e7bd.onnx`（OnnxTR DB MobileNetV3-Large，Apache-2.0）。
- pose：`https://hf-mirror.com/Xenova/movenet-singlepose-lightning/resolve/main/onnx/model.onnx`（MoveNet Lightning，TF Hub 社区 ONNX 转换）。
- classifier：`https://hf-mirror.com/onnx-community/mobilenet_v2_1.0_224/resolve/main/onnx/model.onnx`（MobileNetV2 1.0 224，Apache-2.0）；标签 `.../resolve/main/config.json`。

待对齐项：
- **classifier 预处理口径**：当前 runner 直接 stretch 到 224×224，未复现上游 shortest_edge 256 + center crop 224；`064` 门禁只校验跑通、分数有限在界内、重复确定性。
- **document-quad**：无公开权重，仅合同图覆盖。
