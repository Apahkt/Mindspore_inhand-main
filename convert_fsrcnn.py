"""
FSRCNN 模型转换脚本 — 生成 MindSpore Lite 可用的 .ms 文件
===========================================================
用法: pip install mindspore numpy
      python convert_fsrcnn.py

输出: super_resolution.ms (放在 superresolution/src/main/assets/ 下)
"""

import os
import sys
import urllib.request
import numpy as np

# --- 第1步: 检查环境 ---
print("[1/5] 检查 MindSpore 环境...")
try:
    import mindspore as ms
    from mindspore import nn, Tensor, context
    from mindspore.train.serialization import load_checkpoint, save_checkpoint, export
    print(f"  MindSpore {ms.__version__} 已就绪")
except ImportError:
    print("  请先安装: pip install mindspore")
    sys.exit(1)

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


# --- 第2步: 定义 FSRCNN 模型 ---
print("\n[2/5] 构建 FSRCNN 模型...")

class FSRCNN(nn.Cell):
    """FSRCNN: 快速超分辨率卷积神经网络, 4倍放大"""
    def __init__(self, scale_factor=4, d=56, s=12, m=4):
        super().__init__()
        # 特征提取
        self.extract = nn.SequentialCell([
            nn.Conv2d(3, d, 5, pad_mode='same', has_bias=True),
            nn.PReLU(d)
        ])
        # 收缩
        self.shrink = nn.SequentialCell([
            nn.Conv2d(d, s, 1, has_bias=True),
            nn.PReLU(s)
        ])
        # 映射层(m个)
        mapping = []
        for _ in range(m):
            mapping.extend([
                nn.Conv2d(s, s, 3, pad_mode='same', has_bias=True),
                nn.PReLU(s)
            ])
        self.mapping = nn.SequentialCell(mapping)
        # 扩张
        self.expand = nn.SequentialCell([
            nn.Conv2d(s, d, 1, has_bias=True),
            nn.PReLU(d)
        ])
        # 反卷积放大
        self.deconv = nn.Conv2dTranspose(d, 3, 9, stride=scale_factor,
                                          pad_mode='same', has_bias=True)

    def construct(self, x):
        x = self.extract(x)
        x = self.shrink(x)
        x = self.mapping(x)
        x = self.expand(x)
        x = self.deconv(x)
        return x


# --- 第3步: 尝试下载预训练权重 ---
print("\n[3/5] 获取模型权重...")
model = FSRCNN(scale_factor=4, d=56, s=12, m=4)

# 尝试从 MindSpore 模型库下载权重
ckpt_urls = [
    "https://download.mindspore.cn/model_zoo/official/cv/fsrcnn/fsrcnn_ascend_v190_coco2017_official_cv_psnr30.15.ckpt",
    "https://download.mindspore.cn/model_zoo/official/cv/srcnn/srcnn.ckpt",
]

ckpt_file = "fsrcnn.ckpt"
downloaded = False

for url in ckpt_urls:
    try:
        print(f"  尝试下载: {url}")
        urllib.request.urlretrieve(url, ckpt_file)
        size = os.path.getsize(ckpt_file)
        if size > 10000:
            print(f"  下载成功 ({size} bytes)")
            downloaded = True
            break
    except Exception as e:
        print(f"  失败: {e}")

if downloaded:
    try:
        param_dict = load_checkpoint(ckpt_file)
        ms.load_param_into_net(model, param_dict)
        print("  权重加载成功")
    except Exception as e:
        print(f"  权重加载失败, 将使用随机权重(效果较差): {e}")
        downloaded = False
else:
    print("  ⚠ 无法下载预训练权重")
    print("  模型将使用随机初始化权重(仅用于演示流程)")
    print("  如需真实效果, 请手动下载 .ckpt 文件后重新运行本脚本")
    # 做一次前向传播初始化参数
    dummy = Tensor(np.random.randn(1, 3, 32, 32).astype(np.float32))
    _ = model(dummy)


# --- 第4步: 导出为 MINDIR 然后转换为 .ms ---
print("\n[4/5] 导出模型...")
input_tensor = Tensor(np.ones([1, 3, 128, 128], dtype=np.float32))
mindir_file = "fsrcnn.mindir"

export(model, input_tensor, file_name=mindir_file, file_format="MINDIR")
print(f"  已导出: {mindir_file}")


# --- 第5步: 使用 converter_lite 转换为 .ms 并量化 ---
print("\n[5/5] 转换为 MindSpore Lite 格式(.ms)并量化...")

# 查找 converter_lite 工具
import subprocess
import shutil

ms_file = "super_resolution.ms"

# converter_lite 通常在 MindSpore 安装目录下
converter = None
possible_paths = [
    "converter_lite",
    shutil.which("converter_lite"),
]

# 尝试在 pip 安装目录下找
try:
    import mindspore
    ms_dir = os.path.dirname(mindspore.__file__)
    lite_dir = os.path.join(ms_dir, "lite")
    if os.path.isdir(lite_dir):
        for root, dirs, files in os.walk(lite_dir):
            for f in files:
                if f == "converter_lite" or f == "converter_lite.exe":
                    possible_paths.insert(0, os.path.join(root, f))
except:
    pass

for path in possible_paths:
    if path and os.path.exists(str(path)):
        converter = path
        break

if converter:
    print(f"  找到 converter_lite: {converter}")
    try:
        # 先转未量化版本
        cmd = [converter, "--fmk=MINDIR", f"--modelFile={mindir_file}",
               f"--outputFile={ms_file}"]
        subprocess.run(cmd, check=True)
        print(f"  已生成: {ms_file}")
        print(f"  文件大小: {os.path.getsize(ms_file) / 1024:.1f} KB")

        # 再转量化版本
        quant_file = "super_resolution_quant.ms"
        cmd_quant = [converter, "--fmk=MINDIR", f"--modelFile={mindir_file}",
                     f"--outputFile={quant_file}", "--quantType=WeightQuant",
                     "--bitNum=8"]
        subprocess.run(cmd_quant, check=True)
        print(f"  量化版本: {quant_file}")
        print(f"  量化后大小: {os.path.getsize(quant_file) / 1024:.1f} KB")
    except subprocess.CalledProcessError as e:
        print(f"  转换失败: {e}")
        print("  请手动执行: converter_lite --fmk=MINDIR --modelFile=fsrcnn.mindir --outputFile=super_resolution.ms")
else:
    print("  ⚠ 未找到 converter_lite 工具")
    print("  请手动转换:")
    print("  1. 找到 MindSpore 安装目录下的 converter_lite")
    print("  2. 执行: converter_lite --fmk=MINDIR --modelFile=fsrcnn.mindir --outputFile=super_resolution.ms")
    print("  3. 量化: converter_lite --fmk=MINDIR --modelFile=fsrcnn.mindir --outputFile=super_resolution_quant.ms --quantType=WeightQuant")

print("\n" + "=" * 60)
print("完成! 将生成的 super_resolution.ms 复制到:")
print("  superresolution/src/main/assets/super_resolution.ms")
print("=" * 60)
