"""重新训练 SRCNN 并导出 ONNX → 转换为 .ms"""
import os, sys, glob, urllib.request, subprocess, shutil
import numpy as np
from PIL import Image
import mindspore as ms
from mindspore import nn, Tensor
from mindspore.train.serialization import export, save_checkpoint

ms.set_context(mode=ms.GRAPH_MODE, device_target='CPU')

print("=" * 50)
print("SRCNN 训练 → ONNX 导出 → 转换 .ms")
print("=" * 50)

# ---- 1. 准备数据 ----
print("\n[1/4] 准备训练数据...")
train_dir = "_train_data"
os.makedirs(train_dir, exist_ok=True)

# 生成 200 个随机图像补丁用于训练（比之前效果好）
np.random.seed(42)
patches = []
for _ in range(200):
    # 模拟自然图像: 低频背景 + 高频纹理
    lo_freq = np.random.randn(1, 1, 3) * 0.3 + 0.5
    hi_freq = np.random.randn(64, 64, 3) * 0.15
    patch = np.broadcast_to(lo_freq, (64, 64, 3)) + hi_freq
    patch = np.clip(patch, 0, 1).astype(np.float32)
    patches.append(patch)

inputs_data, targets_data = [], []
for p in patches:
    h, w = p.shape[:2]
    lo = np.array(Image.fromarray((p*255).astype(np.uint8)).resize((w//2, h//2), Image.BICUBIC))
    lo = np.array(Image.fromarray(lo).resize((w, h), Image.BICUBIC), dtype=np.float32) / 255.0
    inputs_data.append(lo)
    targets_data.append(p)

inputs_data = np.array(inputs_data, dtype=np.float32).transpose(0, 3, 1, 2)
targets_data = np.array(targets_data, dtype=np.float32).transpose(0, 3, 1, 2)
print(f"  训练样本: {len(inputs_data)} 对")

# ---- 2. 训练 ----
print("\n[2/4] 训练 SRCNN...")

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
        return self.conv3(x)

model = SRCNN()
loss_fn = nn.MSELoss()
optim = nn.Adam(model.trainable_params(), learning_rate=0.001)

def forward_fn(x, y):
    return loss_fn(model(x), y)

grad_fn = ms.value_and_grad(forward_fn, None, optim.parameters)

def train_step(x, y):
    loss, grads = grad_fn(x, y)
    optim(grads)
    return loss

ds = ms.dataset.NumpySlicesDataset({"data": inputs_data, "label": targets_data}, shuffle=True).batch(8, drop_remainder=True)

for epoch in range(200):
    loss_sum = 0
    steps = 0
    for b in ds.create_dict_iterator():
        ls = train_step(Tensor(b["data"]), Tensor(b["label"]))
        loss_sum += ls.asnumpy()
        steps += 1
    if (epoch + 1) % 40 == 0:
        print(f"  Epoch {epoch+1}/200, Loss: {loss_sum/steps:.6f}")

print(f"  训练完成, Loss: {loss_sum/steps:.6f}")

# ---- 3. 导出 ONNX ----
print("\n[3/4] 导出 ONNX...")
dummy = Tensor(np.ones([1, 3, 128, 128], dtype=np.float32))
ms.onnx.export(model, dummy, file_name="srcnn.onnx")
print(f"  ONNX: srcnn.onnx ({os.path.getsize('srcnn.onnx')/1024:.1f} KB)")

# ---- 4. 转换 .ms ----
print("\n[4/4] 转换为 .ms...")
conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"

if os.path.exists(conv):
    subprocess.run([conv, "--fmk=ONNX", "--modelFile=srcnn.onnx",
                     "--outputFile=super_resolution.ms"], check=True)
    print(f"  super_resolution.ms ({os.path.getsize('super_resolution.ms')/1024:.1f} KB)")

    print("\n" + "=" * 50)
    print("完成! 将 super_resolution.ms 复制到:")
    print("  superresolution/src/main/assets/super_resolution.ms")
    print("=" * 50)
else:
    print("  找不到 converter_lite, 手动执行:")
    print(f"  {conv} --fmk=ONNX --modelFile=srcnn.onnx --outputFile=super_resolution.ms")
