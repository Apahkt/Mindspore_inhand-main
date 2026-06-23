"""乐器识别 v3: 64维特征向量 + MLP, 稳定训练"""
import os, subprocess
import numpy as np

print("="*50)
print("乐器识别 v3: 特征向量 + MLP")
print("="*50)

N_CLASSES = 8
NAMES = ["钢琴","吉他","小提琴","鼓","萨克斯","长笛","大提琴","小号"]
N_PER_CLASS = 500
FEAT_DIM = 64

np.random.seed(42)

def gen_features(cls_id):
    """生成64维特征, 模拟真实梅尔频谱的时间平均分布"""
    # 基础: 真实的梅尔频谱低频能量高, 高频衰减(1/f特性)
    base = 0.3 / (1 + 0.05 * np.arange(FEAT_DIM))
    noise = np.random.randn(FEAT_DIM).astype(np.float32) * 0.08

    # 每种乐器在基础频谱上叠加不同的共振峰结构
    if cls_id == 0:  # 钢琴 - 宽广, 多共振峰
        peaks = [(12,0.8), (22,0.6), (35,0.5), (45,0.3)]
    elif cls_id == 1:  # 吉他 - 中频, 弹拨共振
        peaks = [(18,1.2), (28,0.7), (38,0.3)]
    elif cls_id == 2:  # 小提琴 - 中高频丰富泛音
        peaks = [(20,0.7), (30,0.9), (40,0.8), (48,0.5)]
    elif cls_id == 3:  # 鼓 - 全频带, 极低频突出
        peaks = [(3,2.5), (10,1.0), (25,0.5), (45,0.3)]
        noise *= 3  # 鼓的噪声基底高
    elif cls_id == 4:  # 萨克斯 - 中低频柔, 奇次谐波
        peaks = [(10,1.5), (22,0.8), (35,0.4)]
    elif cls_id == 5:  # 长笛 - 高频窄, 几乎无低频
        base *= 0.3  # 整体能量低
        peaks = [(38,1.8), (48,1.0)]
        # 低频极弱
        base[:20] *= 0.15
    elif cls_id == 6:  # 大提琴 - 低频, 密集低次谐波
        peaks = [(5,2.0), (12,1.2), (20,0.7), (28,0.4)]
    elif cls_id == 7:  # 小号 - 中高频亮, 多泛音
        peaks = [(18,0.9), (26,1.2), (35,0.8), (44,0.6), (52,0.3)]

    feat = base + noise
    for center, amp in peaks:
        band = np.exp(-0.1 * ((np.arange(FEAT_DIM) - center)**2))
        feat += band * amp * (0.7 + 0.6*np.random.random())

    # 模拟随机音量变化
    feat *= np.random.uniform(0.5, 1.5)
    feat = np.clip(feat, 0, None)
    feat = feat / (feat.max() + 0.01)
    return feat

print("\n[1/3] 生成数据...")
X, Y = [], []
for c in range(N_CLASSES):
    for _ in range(N_PER_CLASS):
        X.append(gen_features(c))
        Y.append(c)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.int32)
idx = np.random.permutation(len(X))
split = int(len(X) * 0.85)
X_tr, X_val = X[idx[:split]], X[idx[split:]]
Y_tr, Y_val = Y[idx[:split]], Y[idx[split:]]
print(f"  训练: {len(X_tr)}, 验证: {len(X_val)}")
print(f"  特征维度: {FEAT_DIM}")

print("\n[2/3] 训练 MLP...")
import mindspore as ms
from mindspore import nn, Tensor

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

net = nn.SequentialCell([
    nn.Dense(FEAT_DIM, 256), nn.ReLU(),
    nn.Dense(256, 128), nn.ReLU(),
    nn.Dense(128, 64), nn.ReLU(),
    nn.Dense(64, N_CLASSES)
])

loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
optim = nn.Adam(net.trainable_params(), learning_rate=0.001)

def fwd(x,y): return loss_fn(net(x), y)
grad_fn = ms.value_and_grad(fwd, None, optim.parameters)

def step(x,y):
    l,g = grad_fn(x,y); optim(g); return l

ds_tr = ms.dataset.NumpySlicesDataset({'d':X_tr,'l':Y_tr}).batch(64,drop_remainder=True)
ds_val = ms.dataset.NumpySlicesDataset({'d':X_val,'l':Y_val}).batch(128)

for ep in range(50):
    ls,n=0,0
    net.set_train(True)
    for b in ds_tr.create_dict_iterator():
        ls += step(Tensor(b['d']),Tensor(b['l'])).asnumpy(); n+=1
    if (ep+1)%10==0:
        net.set_train(False)
        corr,tot=0,0
        for b in ds_val.create_dict_iterator():
            p=net(Tensor(b['d'])).argmax(1).asnumpy()
            corr+=(p==b['l'].asnumpy()).sum(); tot+=len(p)
        print(f"  Epoch {ep+1}/50, Loss: {ls/n:.4f}, Val Acc: {100*corr/tot:.1f}%")
print(f"  完成, Loss: {ls/n:.4f}")

print(f"\n[3/3] 导出 ONNX → .ms")
dummy = Tensor(np.ones([1, FEAT_DIM], dtype=np.float32))
ms.onnx.export(net, dummy, file_name="instrument.onnx")
print(f"  instrument.onnx ({os.path.getsize('instrument.onnx')/1024:.1f} KB)")

conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
subprocess.run([conv, "--fmk=ONNX", "--modelFile=instrument.onnx",
                 "--outputFile=instrument.ms"], check=True)
sz = os.path.getsize('instrument.ms')
print(f"  instrument.ms ({sz/1024:.1f} KB)")

# 复制到 assets
import shutil
dst_dir = "instrument/src/main/assets"
os.makedirs(dst_dir, exist_ok=True)
shutil.copy("instrument.ms", os.path.join(dst_dir, "instrument.ms"))
print(f"  已复制到 {dst_dir}/instrument.ms")
