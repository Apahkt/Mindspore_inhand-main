"""
超分辨率模型训练 + 转换脚本
==========================
功能: 训练一个轻量 SRCNN 模型(3层卷积), 导出为 MindSpore Lite .ms 格式并量化

用法:
  pip install mindspore numpy pillow
  python train_and_convert.py

输出:
  super_resolution.ms        — 未量化模型
  super_resolution_quant.ms  — INT8 量化模型 (推荐用于手机)
"""

import os, sys, glob, urllib.request, subprocess, shutil

print("=" * 60)
print("超分辨率模型训练与转换工具")
print("=" * 60)

# ---- 第1步: 检查环境 ----
print("\n[1/6] 检查环境...")
try:
    import numpy as np
    from PIL import Image
    import mindspore as ms
    from mindspore import nn, Tensor, context
    from mindspore.train.serialization import export
    print(f"  MindSpore {ms.__version__} ✓")
    print(f"  NumPy {np.__version__} ✓")
except ImportError as e:
    print(f"  缺少依赖: {e}")
    print("  请执行: pip install mindspore numpy pillow")
    sys.exit(1)

context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

# ---- 第2步: 构建小型训练数据集 ----
print("\n[2/6] 准备训练数据...")

train_dir = "_train_data"
os.makedirs(train_dir, exist_ok=True)

# 用 Set5 数据集（5张经典测试图）作为训练基础
set5_urls = [
    "https://github.com/jbhuang0604/SelfExSR/raw/master/data/Set5/baby_GT.bmp",
    "https://github.com/jbhuang0604/SelfExSR/raw/master/data/Set5/bird_GT.bmp",
    "https://github.com/jbhuang0604/SelfExSR/raw/master/data/Set5/butterfly_GT.bmp",
    "https://github.com/jbhuang0604/SelfExSR/raw/master/data/Set5/head_GT.bmp",
    "https://github.com/jbhuang0604/SelfExSR/raw/master/data/Set5/woman_GT.bmp",
]

downloaded = 0
for url in set5_urls:
    fname = os.path.join(train_dir, os.path.basename(url))
    if os.path.exists(fname):
        downloaded += 1
        continue
    try:
        print(f"  下载: {os.path.basename(url)}")
        urllib.request.urlretrieve(url, fname)
        downloaded += 1
    except Exception as e:
        print(f"  跳过 ({e})")

print(f"  训练图片: {downloaded} 张")

# 从训练图片裁切 64x64 小块作为训练数据
patches = []
for f in glob.glob(os.path.join(train_dir, "*.bmp")):
    try:
        img = Image.open(f).convert("RGB")
        arr = np.array(img, dtype=np.float32) / 255.0
        h, w = arr.shape[:2]
        for y in range(0, h - 64, 64):
            for x in range(0, w - 64, 64):
                patch = arr[y:y+64, x:x+64]
                if patch.shape[0] == 64 and patch.shape[1] == 64:
                    patches.append(patch)
    except Exception as e:
        print(f"  读取失败 {f}: {e}")

print(f"  裁切出 {len(patches)} 个 64x64 训练块")

if len(patches) < 10:
    print("  训练数据不足，生成随机补丁...")
    for _ in range(50):
        noise = np.random.rand(64, 64, 3).astype(np.float32)
        patches.append(noise)

# 构建训练对: input=2x降采样, target=原始
inputs, targets = [], []
for p in patches:
    h, w = p.shape[:2]
    lo = np.array(Image.fromarray((p*255).astype(np.uint8)).resize((w//2, h//2), Image.BICUBIC))
    lo = np.array(Image.fromarray(lo).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    inputs.append(lo)
    targets.append(p)

inputs = np.array(inputs, dtype=np.float32).transpose(0, 3, 1, 2)   # NCHW
targets = np.array(targets, dtype=np.float32).transpose(0, 3, 1, 2)

print(f"  训练样本: {len(inputs)} 对")

# ---- 第3步: 定义 SRCNN 模型 ----
print("\n[3/6] 构建 SRCNN 模型...")

class SRCNN(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 9, pad_mode='same', has_bias=True)
        self.conv2 = nn.Conv2d(64, 32, 1, pad_mode='same', has_bias=True)
        self.conv3 = nn.Conv2d(32, 3, 5, pad_mode='same', has_bias=True)
        self.relu = nn.ReLU()

    def construct(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x

model = SRCNN()
loss_fn = nn.MSELoss()
optimizer = nn.Adam(model.trainable_params(), learning_rate=1e-4)

print(f"  参数量: {sum(p.size for p in model.trainable_params()):,}")

# ---- 第4步: 训练 ----
print("\n[4/6] 训练模型 (CPU, 需要几分钟)...")

def forward_fn(data, label):
    logits = model(data)
    loss = loss_fn(logits, label)
    return loss

grad_fn = ms.value_and_grad(forward_fn, None, optimizer.parameters)

def train_step(data, label):
    loss, grads = grad_fn(data, label)
    optimizer(grads)
    return loss

dataset = ms.dataset.NumpySlicesDataset({"data": inputs, "label": targets}, shuffle=True)
dataset = dataset.batch(8, drop_remainder=True)

epochs = 300
for epoch in range(epochs):
    total_loss = 0
    steps = 0
    for batch in dataset.create_dict_iterator():
        loss = train_step(Tensor(batch["data"]), Tensor(batch["label"]))
        total_loss += loss.asnumpy()
        steps += 1
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/steps:.6f}")

print(f"  训练完成, 最终 Loss: {total_loss/steps:.6f}")

# ---- 第5步: 导出 MINDIR ----
print("\n[5/6] 导出 MINDIR...")
dummy = Tensor(np.ones([1, 3, 128, 128], dtype=np.float32))
mindir_file = "srcnn.mindir"

export(model, dummy, file_name=mindir_file, file_format="MINDIR")
print(f"  已导出: {mindir_file}")

# ---- 第6步: 转换为 .ms 并量化 ----
print("\n[6/6] 转换为 MindSpore Lite 格式 (.ms)...")

# 找 converter_lite
converter = shutil.which("converter_lite")
if not converter:
    try:
        import mindspore as _ms
        ms_root = os.path.dirname(_ms.__file__)
        for root, dirs, files in os.walk(ms_root):
            for f in files:
                if f in ("converter_lite", "converter_lite.exe"):
                    converter = os.path.join(root, f)
                    break
            if converter:
                break
    except:
        pass

out_ms = "super_resolution.ms"
out_quant = "super_resolution_quant.ms"

def run_convert(extra_args, out_name, desc):
    if converter:
        cmd = [converter, "--fmk=MINDIR", f"--modelFile={mindir_file}",
               f"--outputFile={out_name}"] + extra_args
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            sz = os.path.getsize(out_name) if os.path.exists(out_name) else 0
            print(f"  {desc}: {out_name} ({sz/1024:.1f} KB)")
            return True
        except subprocess.CalledProcessError as e:
            print(f"  {desc} 失败: {e.stderr.decode() if e.stderr else e}")
    else:
        print(f"  未找到 converter_lite, 请手动执行:")
        print(f"    converter_lite --fmk=MINDIR --modelFile={mindir_file} --outputFile={out_name} {' '.join(extra_args)}")
    return False

run_convert([], out_ms, "未量化")
run_convert(["--quantType=WeightQuant", "--bitNum=8"], out_quant, "INT8量化")

print("\n" + "=" * 60)
print("完成!")
print(f"  未量化: {out_ms}")
print(f"  量  化: {out_quant} (推荐)")
print(f"\n将这两个文件之一重命名为 super_resolution.ms 并放到:")
print(f"  superresolution/src/main/assets/super_resolution.ms")
print("=" * 60)
