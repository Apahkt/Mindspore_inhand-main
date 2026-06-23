"""文本情感分析模型: 字符特征 → MLP → 3分类(正面/负面/中性)"""
import os, subprocess, shutil
import numpy as np

print("="*50)
print("情感分析模型训练")
print("="*50)

FEAT_DIM = 128
N_CLASSES = 3  # 0=负面, 1=中性, 2=正面

# 128个情感特征字符
POS_CHARS = list("好棒赞优秀喜欢开心满意高兴完美精彩给力值得推荐超值牛逼舒服温暖感动惊喜")
NEG_CHARS = list("差烂讨厌垃圾恶心失望后悔愤怒难过伤心糟糕坑爹骗坑害麻烦郁闷烦躁痛苦")
NEU_CHARS = list("的了在是我有这个不他一人中大来上到们说子时为出就也要会可下过天去能对")

# 补齐到128
all_chars = list(set(POS_CHARS + NEG_CHARS + NEU_CHARS))
while len(all_chars) < FEAT_DIM:
    all_chars.append(chr(0x4e00 + len(all_chars)))
all_chars = all_chars[:FEAT_DIM]
char_to_idx = {c: i for i, c in enumerate(all_chars)}

print(f"\n[1/3] 特征词典: {len(char_to_idx)}字")

# 生成训练数据
np.random.seed(42)
X, Y = [], []

# 正面模板
pos_templates = [
    "这个东西真的很{pos}", "质量{pos}", "非常{pos}的一次体验",
    "太{pos}了", "真心{pos}", "用起来{pos}", "效果{pos}",
    "{pos}得不得了", "买了不后悔真心{pos}", "大家都说{pos}",
    "简直是{pos}爆了", "第一次用感觉{pos}", "推荐购买因为{pos}"
]
neg_templates = [
    "这个东西太{neg}了", "质量{neg}", "非常{neg}",
    "{neg}死了", "真心{neg}的一次体验", "用起来{neg}",
    "效果{neg}", "买了后悔{neg}", "大家别买{neg}",
    "{neg}得想哭", "简直是{neg}垃圾", "不建议购买{neg}"
]
neu_templates = [
    "还可以吧", "一般般没什么特别", "凑合用",
    "不好不坏", "就那样", "还行没觉得特别好也没特别差",
    "中规中矩的表现", "能用但不够惊艳", "普通的水平"
]

def gen_sample(templates, label):
    tpl = np.random.choice(templates)
    if label == 0:
        word = np.random.choice(NEG_CHARS)
        text = tpl.replace("{neg}", word)
    elif label == 2:
        word = np.random.choice(POS_CHARS)
        text = tpl.replace("{pos}", word)
    else:
        text = tpl

    # 特征: 字符频率
    feat = np.zeros(FEAT_DIM, dtype=np.float32)
    for c in text:
        if c in char_to_idx:
            feat[char_to_idx[c]] += 1
    # 归一化
    total = feat.sum()
    if total > 0:
        feat /= total
    return feat

for _ in range(2000):
    X.append(gen_sample(pos_templates, 2))
    Y.append(2)
    X.append(gen_sample(neg_templates, 0))
    Y.append(0)
    X.append(gen_sample(neu_templates, 1))
    Y.append(1)

X = np.array(X, dtype=np.float32)
Y = np.array(Y, dtype=np.int32)
idx = np.random.permutation(len(X))
split = int(len(X) * 0.85)
X_tr, X_val = X[idx[:split]], X[idx[split:]]
Y_tr, Y_val = Y[idx[:split]], Y[idx[split:]]
print(f"  训练: {len(X_tr)}, 验证: {len(X_val)}")

# 训练
print("\n[2/3] 训练 MLP...")
import mindspore as ms
from mindspore import nn, Tensor

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

net = nn.SequentialCell([
    nn.Dense(FEAT_DIM, 64), nn.ReLU(),
    nn.Dense(64, 32), nn.ReLU(),
    nn.Dense(32, N_CLASSES)
])

loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
optim = nn.Adam(net.trainable_params(), learning_rate=0.001)

def fwd(x,y): return loss_fn(net(x), y)
grad_fn = ms.value_and_grad(fwd, None, optim.parameters)

def step(x,y):
    l,g = grad_fn(x,y); optim(g); return l

ds_tr = ms.dataset.NumpySlicesDataset({'d':X_tr,'l':Y_tr}).batch(64,drop_remainder=True)
ds_val = ms.dataset.NumpySlicesDataset({'d':X_val,'l':Y_val}).batch(128)

for ep in range(40):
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
        print(f"  Epoch {ep+1}/40, Loss: {ls/n:.4f}, Val Acc: {100*corr/tot:.1f}%")
print(f"  完成, Loss: {ls/n:.4f}")

# 导出
print(f"\n[3/3] 导出...")
dummy = Tensor(np.ones([1, FEAT_DIM], dtype=np.float32))
ms.onnx.export(net, dummy, file_name="sentiment.onnx")
print(f"  sentiment.onnx ({os.path.getsize('sentiment.onnx')/1024:.1f} KB)")

conv = r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
subprocess.run([conv,"--fmk=ONNX","--modelFile=sentiment.onnx",
                 "--outputFile=sentiment.ms"], check=True)
print(f"  sentiment.ms ({os.path.getsize('sentiment.ms')/1024:.1f} KB)")

dst = "sentiment/src/main/assets"
os.makedirs(dst, exist_ok=True)
shutil.copy("sentiment.ms", os.path.join(dst, "sentiment.ms"))
print(f"  → {dst}/sentiment.ms")
