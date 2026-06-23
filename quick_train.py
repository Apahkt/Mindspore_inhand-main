"""最简训练: 30轮, 50样本"""
import os, subprocess, time
import numpy as np
import mindspore as ms
from mindspore import nn, Tensor

ms.set_context(mode=ms.PYNATIVE_MODE, device_target='CPU')

# 50张128×128合成图
np.random.seed(42)
def gen_img(s):
    np.random.seed(s)
    x=np.linspace(0,4*np.pi,128); y=np.linspace(0,4*np.pi,128)
    Xg,Yg=np.meshgrid(x,y)
    r=0.5+0.3*np.sin(Xg*1.7)+0.2*np.cos(Yg*2.1)
    g=0.5+0.3*np.cos(Yg*1.9)+0.2*np.sin(Xg*2.3+Yg)
    b=0.5+0.3*np.sin(Xg+Yg)+0.2*np.cos(Xg*2.7-Yg)
    return np.clip(np.stack([r,g,b],-1),0,1).astype(np.float32)

Xs=[]; Ys=[]
for i in range(50):
    hr=gen_img(i)
    lr=np.zeros_like(hr)
    for c in range(3):
        lr[:,:,c]=hr[::2,::2,c].repeat(2,0).repeat(2,1)
    Xs.append(lr.transpose(2,0,1))
    Ys.append(hr.transpose(2,0,1))
X=np.array(Xs); Y=np.array(Ys)
print(f"Data: {X.shape} → {Y.shape}")

# 模型
class S(nn.Cell):
    def __init__(self):
        super().__init__()
        self.c1=nn.Conv2d(3,32,5,pad_mode='same',has_bias=True)
        self.c2=nn.Conv2d(32,3,3,pad_mode='same',has_bias=True)
        self.relu=nn.ReLU()
    def construct(self,x):
        return self.c2(self.relu(self.c1(x)))

model=S()
loss_fn=nn.MSELoss()
opt=nn.Adam(model.trainable_params(),0.001)

def step(x,y):
    l=loss_fn(model(x),y)
    return ms.value_and_grad(lambda a,b:loss_fn(model(a),b),None,opt.parameters)(x,y)

print("Training...")
t0=time.time()
ds=ms.dataset.NumpySlicesDataset({"d":X,"l":Y}).batch(8)
for ep in range(30):
    ls,n=0,0
    for b in ds.create_dict_iterator():
        l,g=step(Tensor(b["d"]),Tensor(b["l"]))
        opt(g); ls+=l.asnumpy(); n+=1
    if (ep+1)%10==0: print(f"  {ep+1}/30 Loss={ls/n:.6f}")
print(f"Done in {time.time()-t0:.0f}s")

# 导出
dummy=Tensor(np.ones([1,3,128,128],dtype=np.float32))
ms.onnx.export(model,dummy,file_name="superres.onnx")
print(f"ONNX: {os.path.getsize('superres.onnx')/1024:.1f}KB")

conv=r"D:\CA\files\mindspore-lite-1.7.0-win-x64\tools\converter\converter_lite.exe"
subprocess.run([conv,"--fmk=ONNX","--modelFile=superres.onnx","--outputFile=super_resolution.ms"])
print(f"MS: {os.path.getsize('super_resolution.ms')/1024:.1f}KB")
print("Done! → superresolution/src/main/assets/super_resolution.ms")
