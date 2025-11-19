# 用于生成CAM图
import os
import cv2
import numpy as np
import torch
import random
from PIL import Image
from torchvision import transforms
from .model import ButterflyNet
from .utils import mkdir_if_missing

class GradCAM:
    def __init__(self, model, target_layer_module):
        self.model = model
        self.model.eval()
        self.device = next(model.parameters()).device
        self.gradients = None
        self.activations = None
        # 注册钩子
        target_layer_module.register_forward_hook(self.save_activation)
        target_layer_module.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, input_tensor, class_idx=None):
        x = input_tensor.unsqueeze(0).to(self.device)
        self.model.zero_grad()
        outputs = self.model(x)
        if class_idx is None:
            class_idx = int(outputs.argmax(dim=1).item())
        score = outputs[0, class_idx]
        score.backward(retain_graph=True)
        grads = self.gradients[0]  
        acts = self.activations[0]  
        weights = torch.mean(grads, dim=(1,2), keepdim=True)  # [C,1,1]
        cam = torch.sum(weights * acts, dim=0)  # [h,w]
        cam = torch.relu(cam)
        cam = cam - cam.min()
        if cam.max() != 0:
            cam = cam / cam.max()
        cam_np = cam.cpu().numpy()
        return cam_np

def make_cam_images(cfg, classes, input_size, num_images=20):
    device = torch.device("cuda")
    ckpt_path = os.path.join(cfg['paths']['ckpt_dir'], 'best_model.pth')
    ckpt = torch.load(ckpt_path, map_location=device)
    model = ButterflyNet(num_classes=len(classes), input_size=input_size, dropout=cfg['model'].get('dropout',0.5))
    model.load_state_dict(ckpt['model_state'])
    model.to(device)
    model.eval()

    # 获得最后一个卷积层输出
    last_conv = model.get_last_conv()
    camer = GradCAM(model, last_conv)

    # 图像预处理
    mean = tuple(cfg['data'].get('mean', [0.485,0.456,0.406]))
    std = tuple(cfg['data'].get('std', [0.229,0.224,0.225]))
    preprocess = transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    # 收集图片路径
    root = cfg['data']['root']
    all_imgs = []
    
    # 收集所有图片路径
    for cls in os.listdir(root):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir): 
            continue
        files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir) 
                if f.lower().endswith(('.jpg','.png','.jpeg'))]
        all_imgs.extend(files)
    
    # 随机选择指定数量的图片，种子固定为42
    random.seed(42)
    if len(all_imgs) > num_images:
        selected_imgs = random.sample(all_imgs, num_images)
    else:
        selected_imgs = all_imgs
        print(f"Only found {len(all_imgs)} images, generating CAM for all")

    out_dir = os.path.join(cfg['paths']['outputs_dir'], 'cam')
    mkdir_if_missing(out_dir)

    for i, img_path in enumerate(selected_imgs):
        pil_img = Image.open(img_path).convert('RGB')
        img_tensor = preprocess(pil_img)
        heatmap = camer(img_tensor, class_idx=None)  
            
        # 转换为原始图片大小用于叠加
        hmap = cv2.resize((heatmap * 255).astype('uint8'), pil_img.size)
        colored = cv2.applyColorMap(hmap, cv2.COLORMAP_JET)
        orig = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(orig, 0.6, colored, 0.4, 0)
         
        # 生成唯一的输出文件名
        base_name = os.path.basename(img_path)
        name, ext = os.path.splitext(base_name)
        out_name = f"{name}_cam_{i}{ext}"
        out_path = os.path.join(out_dir, out_name)
            
        cv2.imwrite(out_path, overlay)
        print(f"Generated {i+1}/{len(selected_imgs)}: {out_name}")

    print(f"[CAM] Completed! Saved {len(selected_imgs)} CAM visualizations to {out_dir}")