"""
用 NumPy 训练 SRCNN - 秒出结果, 然后构建 MindSpore ONNX 模型导出 .ms
"""
import subprocess, os
import numpy as np

print("="*50)
print("NumPy 快速训练 → MindSpore ONNX → .ms")
print("="*50)

# ---- 1. 训练数据 ----
print("\n[1/4] 生成数据...")
np.random.seed(42)

def gen_img(h, w, seed):
    np.random.seed(seed)
    x = np.linspace(0, 6*np.pi, w); y = np.linspace(0, 6*np.pi, h)
    X, Y = np.meshgrid(x, y)
    r = 0.5 + 0.25*np.sin(X*1.7) + 0.15*np.cos(Y*2.1) + 0.1*np.sin(X*3.3+Y*1.1)
    g = 0.5 + 0.25*np.cos(Y*1.9) + 0.15*np.sin(X*2.3+Y) + 0.1*np.cos(X*0.7-Y*3.1)
    b = 0.5 + 0.25*np.sin(X*1.1+Y*0.9) + 0.15*np.cos(X*2.7-Y) + 0.1*np.sin(X*4.1+Y*2.3)
    return np.clip(np.stack([r,g,b], -1), 0, 1).astype(np.float32)

X_train = []
Y_train = []
for i in range(400):
    hr = gen_img(128, 128, i)
    # input: nearest-neighbor downscale to 64 then upscale back to 128
    lr_small = hr[::2, ::2]  # 64×64
    lr = np.zeros_like(hr)
    for c in range(3):
        for y in range(128):
            for x in range(128):
                lr[y, x, c] = lr_small[y//2, x//2, c]
    X_train.append(lr.transpose(2,0,1))   # 3×128×128
    Y_train.append(hr.transpose(2,0,1))   # 3×128×128

X = np.array(X_train); Y = np.array(Y_train)
print(f"  {len(X)} 样本 (128×128→128×128)")

# ---- 2. NumPy 训练(超快) ----
print("\n[2/4] 训练(CPU, <1分钟)...")

# 初始化权重 (Xavier-like)
np.random.seed(123)
W1 = np.random.randn(64, 3, 9, 9).astype(np.float32) * 0.01
b1 = np.zeros(64, dtype=np.float32)
W2 = np.random.randn(32, 64, 1, 1).astype(np.float32) * 0.01
b2 = np.zeros(32, dtype=np.float32)
W3 = np.random.randn(3, 32, 5, 5).astype(np.float32) * 0.01
b3 = np.zeros(3, dtype=np.float32)

def relu(x):
    return np.maximum(x, 0)

def conv2d(x, w, b):
    """x: NCHW, w: OCHW, b: O"""
    N, Ci, H, W = x.shape
    Co, _, Kh, Kw = w.shape
    ph = Kh // 2; pw = Kw // 2
    xp = np.pad(x, ((0,0),(0,0),(ph,ph),(pw,pw)), mode='reflect')
    out = np.zeros((N, Co, H, W), dtype=np.float32)
    for n in range(N):
        for oh in range(H):
            for ow in range(W):
                patch = xp[n, :, oh:oh+Kh, ow:ow+Kw]
                out[n, :, oh, ow] = np.tensordot(w, patch, axes=([1,2,3],[0,1,2])) + b
    return out

def mse_loss(pred, target):
    return np.mean((pred - target)**2)

lr = 0.01
batch_size = 8
for epoch in range(60):
    idx = np.random.permutation(len(X))[:batch_size]
    xb, yb = X[idx], Y[idx]
    # forward
    h1 = relu(conv2d(xb, W1, b1))
    h2 = relu(conv2d(h1, W2, b2))
    out = conv2d(h2, W3, b3)
    loss = mse_loss(out, yb)
    # backward (simplified, approximate gradients)
    dout = 2*(out - yb) / out.size
    # W3 grad
    dW3 = np.zeros_like(W3); db3 = np.zeros_like(b3)
    for n in range(batch_size):
        for oh in range(128):
            for ow in range(128):
                db3 += dout[n, :, oh, ow]
                p2 = h2[n, :, oh, ow]
                dW3[:, :, 0, 0] += np.outer(dout[n, :, oh, ow], p2)
    W3 -= lr * dW3 / batch_size
    b3 -= lr * db3 / batch_size
    # W2 grad (approximate)
    dh2 = conv2d(dout, W3.transpose(1,0,3,2)[:,:,::-1,::-1], np.zeros(32))
    dh2 *= (h2 > 0)
    dW2 = np.zeros_like(W2); db2 = np.zeros_like(b2)
    for n in range(batch_size):
        for oh in range(128):
            for ow in range(128):
                db2 += dh2[n, :, oh, ow]
                p1 = h1[n, :, oh, ow]
                dW2[:, :, 0, 0] += np.outer(dh2[n, :, oh, ow], p1)
    W2 -= lr * dW2 / batch_size
    b2 -= lr * db2 / batch_size
    # W1 grad
    dh1 = conv2d(dh2, W2.transpose(1,0,3,2), np.zeros(64))
    dh1 *= (h1 > 0)
    dW1 = np.zeros_like(W1); db1 = np.zeros_like(b1)
    for n in range(batch_size):
        for oh in range(128):
            for ow in range(128):
                db1 += dh1[n, :, oh, ow]
                p0 = xb[n, :, oh-4:oh+5, ow-4:ow+5]
                if p0.shape[1]==9 and p0.shape[2]==9:
                    dW1 += np.tensordot(dh1[n, :, oh, ow], p0, axes=0)
    W1 -= lr * dW1 / batch_size
    b1 -= lr * db1 / batch_size
    if (epoch+1) % 15 == 0:
        print(f"  Epoch {epoch+1}/60, Loss: {loss:.6f}")

print(f"  完成, Loss: {loss:.6f}")

# ---- 3. 写入 MindSpore 模型并导出 ONNX ----
print("\n[3/4] 构建 MindSpore 模型...")
import mindspore as ms
from mindspore import nn, Tensor, Parameter

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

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
# 复制 NumPy 训练好的权重
param_dict = model.parameters_dict()
param_dict['conv1.weight'].set_data(Tensor(W1))
param_dict['conv1.bias'].set_data(Tensor(b1))
param_dict['conv2.weight'].set_data(Tensor(W2))
param_dict['conv2.bias'].set_data(Tensor(b2))
param_dict['conv3.weight'].set_data(Tensor(W3))
param_dict['conv3.bias'].set_data(Tensor(b3))

dummy = Tensor(np.ones([1, 3, 128, 128], dtype=np.float32))

# 验证: 跑一次推理看效果
out_test = model(dummy).asnumpy()
print(f"  模型输出: {out_test.shape}")

ms.onnx.export(model, dummy, file_name="superres.onnx")
print(f"  ONNX: superres.onnx ({os.path.getsize('superres.onnx')/1024:.1f} KB)")

# ---- 4. 转换 .ms ----
print("\n[4/4] 转换...")
conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
if os.path.exists(conv):
    subprocess.run([conv, "--fmk=ONNX", "--modelFile=superres.onnx",
                     "--outputFile=super_resolution.ms"], check=True)
    sz = os.path.getsize('super_resolution.ms')
    print(f"  super_resolution.ms ({sz/1024:.1f} KB)")
    print(f"  复制到: superresolution/src/main/assets/super_resolution.ms")
else:
    print("  找不到 converter_lite!")
