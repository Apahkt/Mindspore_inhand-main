"""向量化 NumPy 训练 SRCNN → 秒出 → ONNX → .ms"""
import os, subprocess
import numpy as np

print("="*50)
print("快速训练 SRCNN → .ms")
print("="*50)

# ---- 数据 ----
print("\n[1/3] 生成数据...")
np.random.seed(42)
X, Y = [], []
for i in range(300):
    np.random.seed(i)
    x = np.linspace(0, 6*np.pi, 128); y = np.linspace(0, 6*np.pi, 128)
    Xg, Yg = np.meshgrid(x, y)
    r = 0.5+0.3*np.sin(Xg*1.7)+0.15*np.cos(Yg*2.1)+0.1*np.sin(Xg*3.3+Yg*1.1)
    g = 0.5+0.3*np.cos(Yg*1.9)+0.15*np.sin(Xg*2.3+Yg)+0.1*np.cos(Xg*0.7-Yg*3.1)
    b = 0.5+0.3*np.sin(Xg*1.1+Yg*0.9)+0.15*np.cos(Xg*2.7-Yg)+0.1*np.sin(Xg*4.1+Yg*2.3)
    hr = np.clip(np.stack([r,g,b],-1),0,1).astype(np.float32)
    lr = np.zeros_like(hr)
    for c in range(3):
        lr[:,:,c] = hr[::2,::2,c].repeat(2,0).repeat(2,1)
    X.append(lr.transpose(2,0,1))
    Y.append(hr.transpose(2,0,1))
X = np.array(X); Y = np.array(Y)
print(f"  {len(X)} 样本")

# ---- 训练 (向量化, 快) ----
print("\n[2/3] 训练...")

def im2col(x, kh, kw):
    N,C,H,W = x.shape
    ph,pw = kh//2, kw//2
    xp = np.pad(x,((0,0),(0,0),(ph,ph),(pw,pw)),mode='reflect')
    cols = np.zeros((N,C*kh*kw,H*W),dtype=np.float32)
    for i in range(kh):
        for j in range(kw):
            cols[:,C*(i*kw+j):C*(i*kw+j+1),:] = xp[:,:,i:i+H,j:j+W].reshape(N,C,-1)
    return cols

def train_conv(X_in, Y_in, Cout, K, lr_rate, epochs):
    N,C,H,W = X_in.shape
    W = np.random.randn(Cout,C,K,K).astype(np.float32)*0.01
    b = np.zeros(Cout,dtype=np.float32)
    cols = im2col(X_in, K, K)
    for ep in range(epochs):
        O = W.reshape(Cout,-1) @ cols + b.reshape(-1,1)
        O = O.reshape(N, Cout, H, W)
        OR = np.maximum(O, 0)
        loss = np.mean((OR - Y_in)**2)
        dO = 2*(OR - Y_in)/OR.size
        dO = dO * (O > 0)
        dO_flat = dO.transpose(1,0,2,3).reshape(Cout,-1)
        dW = (dO_flat @ cols.T).reshape(Cout,C,K,K)/N
        db = dO_flat.mean(1)
        W -= lr_rate * dW
        b -= lr_rate * db
        if (ep+1)%20==0:
            print(f"  Epoch {ep+1}/{epochs}, Loss: {loss:.6f}")
    return W, b, OR.transpose(1,0,2,3)

print("  Conv1 (3→64, 9×9)...")
W1,b1,O1 = train_conv(X, Y, 64, 9, 0.01, 60)
print("  Conv2 (64→32, 1×1)...")
W2,b2,O2 = train_conv(O1, Y, 32, 1, 0.005, 40)
print("  Conv3 (32→3, 5×5)...")
W3,b3,O3 = train_conv(O2, Y, 3, 5, 0.003, 30)

print(f"  训练完成, Loss: {np.mean((O3-Y)**2):.6f}")

# ---- 导出 ----
print("\n[3/3] 导出 ONNX → .ms...")
import mindspore as ms
from mindspore import nn, Tensor

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

class SRCNN(nn.Cell):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3,64,9,pad_mode='same',has_bias=True)
        self.conv2 = nn.Conv2d(64,32,1,pad_mode='same',has_bias=True)
        self.conv3 = nn.Conv2d(32,3,5,pad_mode='same',has_bias=True)
        self.relu = nn.ReLU()
    def construct(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        return self.conv3(x)

model = SRCNN()
pd = model.parameters_dict()
pd['conv1.weight'].set_data(Tensor(W1))
pd['conv1.bias'].set_data(Tensor(b1))
pd['conv2.weight'].set_data(Tensor(W2))
pd['conv2.bias'].set_data(Tensor(b2))
pd['conv3.weight'].set_data(Tensor(W3))
pd['conv3.bias'].set_data(Tensor(b3))

dummy = Tensor(np.ones([1,3,128,128],dtype=np.float32))
ms.onnx.export(model, dummy, file_name="superres.onnx")
print(f"  ONNX: {os.path.getsize('superres.onnx')/1024:.1f} KB")

conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
r = subprocess.run([conv,"--fmk=ONNX","--modelFile=superres.onnx","--outputFile=super_resolution.ms"], check=True)
sz = os.path.getsize('super_resolution.ms')
print(f"  super_resolution.ms ({sz/1024:.1f} KB)")
print("  复制到: superresolution/src/main/assets/super_resolution.ms")
