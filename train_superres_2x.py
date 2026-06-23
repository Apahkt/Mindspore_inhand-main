"""
真正的2x超分: 输入模糊图 → 输出2倍大图(带细节恢复)
"""
import os, sys, subprocess
import numpy as np
import mindspore as ms
from mindspore import nn, Tensor

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

print("=" * 50)
print("2x 超分辨率模型训练")
print("=" * 50)

# ---- 1. 生成训练数据 ----
print("\n[1/4] 生成训练数据...")

def gen_texture(h, w, seed):
    np.random.seed(seed)
    x = np.linspace(0, 6*np.pi, w)
    y = np.linspace(0, 6*np.pi, h)
    X, Y = np.meshgrid(x, y)
    # 多频率纹理
    r = 0.5 + 0.25*np.sin(X*1.7) + 0.15*np.cos(Y*2.1) + 0.1*np.sin(X*3.3 + Y*1.1)
    g = 0.5 + 0.25*np.cos(Y*1.9) + 0.15*np.sin(X*2.3 + Y) + 0.1*np.cos(X*0.7 - Y*3.1)
    b = 0.5 + 0.25*np.sin(X*1.1+Y*0.9) + 0.15*np.cos(X*2.7-Y) + 0.1*np.sin(X*4.1+Y*2.3)
    # 圆形
    cx, cy = np.random.randint(w//4, 3*w//4), np.random.randint(h//4, 3*h//4)
    r_ = np.sqrt((X-cx*6*np.pi/w)**2 + (Y-cy*6*np.pi/h)**2)
    r += 0.2*np.sin(r_*2.5)
    g += 0.2*np.cos(r_*3)
    b += 0.2*np.sin(r_*3.5)
    return np.clip(np.stack([r,g,b], -1), 0, 1).astype(np.float32)

# 模型输入128×128 → 输出256×256 (PixelShuffle ×2)
inputs_list, targets_list = [], []

for i in range(800):
    # HR目标: 256×256
    hr = gen_texture(256, 256, i)

    # LR小图: 128×128
    lr_small = np.array([hr[::2, ::2, c] for c in range(3)]).transpose(1,2,0)

    # 模型输入: 128×128 (直接从LR小图来)
    inputs_list.append(lr_small.transpose(2,0,1))       # 3×128×128

    # 目标: 256×256 HR
    targets_list.append(hr.transpose(2,0,1))              # 3×256×256

inputs_np = np.array(inputs_list, dtype=np.float32)
targets_np = np.array(targets_list, dtype=np.float32)
print(f"  样本: {len(inputs_np)} 对 (128×128输入 → 256×256目标)")

# ---- 2. 模型 ----
print("\n[2/4] 构建模型...")

class SR2x(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 5, pad_mode='same', has_bias=True)
        self.conv2 = nn.Conv2d(64, 64, 3, pad_mode='same', has_bias=True)
        self.conv3 = nn.Conv2d(64, 32, 3, pad_mode='same', has_bias=True)
        self.conv4 = nn.Conv2d(32, 12, 3, pad_mode='same', has_bias=True)
        self.relu = nn.ReLU()
        self.ps = nn.PixelShuffle(2)  # 128→256

    def construct(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.conv4(x)
        return self.ps(x)

model = SR2x()
print(f"  参数: {sum(p.size for p in model.trainable_params()):,}")

# ---- 3. 训练 ----
print("\n[3/4] 训练...")
loss_fn = nn.L1Loss()
optim = nn.Adam(model.trainable_params(), learning_rate=0.001)

def forward_fn(x, y):
    return loss_fn(model(x), y)

grad_fn = ms.value_and_grad(forward_fn, None, optim.parameters)

def train_step(x, y):
    loss, grads = grad_fn(x, y)
    optim(grads)
    return loss

ds = ms.dataset.NumpySlicesDataset({"data": inputs_np, "label": targets_np}, shuffle=True)
ds = ds.batch(8, drop_remainder=True)

for epoch in range(200):
    ls, steps = 0, 0
    for b in ds.create_dict_iterator():
        ls += train_step(Tensor(b["data"]), Tensor(b["label"])).asnumpy()
        steps += 1
    if (epoch+1) % 100 == 0:
        print(f"  Epoch {epoch+1}/200, Loss: {ls/steps:.6f}")
print(f"  训练完成, Loss: {ls/steps:.6f}")

# ---- 4. 导出 ----
print("\n[4/4] 导出...")
dummy = Tensor(np.ones([1, 3, 128, 128], dtype=np.float32))
ms.onnx.export(model, dummy, file_name="superres.onnx")
print(f"  ONNX: {os.path.getsize('superres.onnx')/1024:.1f} KB")

conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
if os.path.exists(conv):
    subprocess.run([conv, "--fmk=ONNX", "--modelFile=superres.onnx",
                     "--outputFile=super_resolution.ms"], check=True)
    sz = os.path.getsize('super_resolution.ms')
    print(f"  super_resolution.ms ({sz/1024:.1f} KB)")
    print(f"\n→ 复制到: superresolution/src/main/assets/super_resolution.ms")
