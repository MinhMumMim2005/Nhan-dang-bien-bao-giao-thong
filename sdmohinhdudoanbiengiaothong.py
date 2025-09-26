import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import joblib
import numpy as np

# ==== Load mô hình SVM ====
svm_model = joblib.load("resnet_svm_model.pkl")
print("✅ Đã load mô hình SVM thành công")

# ==== Load ResNet backbone ====
device = torch.device("cpu")  # chạy CPU
resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
backbone = nn.Sequential(*list(resnet.children())[:-1]).to(device)
backbone.eval()

# ==== Transform cho ảnh ====
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ==== Hàm dự đoán ảnh mới ====
def predict_image(img_path):
    img = Image.open(img_path).convert("RGB")
    img_t = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        feat = backbone(img_t)
        feat = feat.view(feat.size(0), -1).cpu().numpy()

    pred = svm_model.predict(feat)[0]
    return pred, img

# ==== GUI Tkinter ====
def open_file():
    file_path = filedialog.askopenfilename(
        filetypes=[("Image files", "*.jpg;*.png;*.jpeg")]
    )
    if file_path:
        pred, img = predict_image(file_path)

        # Resize ảnh về đúng 500x500 luôn (phóng to cả ảnh nhỏ)
        img = img.resize((250, 250), Image.Resampling.LANCZOS)

        img_tk = ImageTk.PhotoImage(img)
        lbl_img.config(image=img_tk)
        lbl_img.image = img_tk

        lbl_result.config(
            text=f"Kết quả dự đoán: {pred}",
            fg="darkblue",
            font=("Arial", 18, "bold")
        )

# ===== Main Window =====
root = tk.Tk()
root.title("🚦 Nhận dạng biển báo giao thông")
root.geometry("600x600")  # cửa sổ to hơn
root.configure(bg="#f0f8ff")  # nền xanh nhạt

# Tiêu đề
lbl_title = tk.Label(
    root, text="🚘 Traffic Sign Recognition 🚘",
    font=("Arial", 20, "bold"), bg="#f0f8ff", fg="darkred"
)
lbl_title.pack(pady=15)

# Nút chọn ảnh
btn_open = tk.Button(
    root, text="📂 Chọn ảnh", command=open_file,
    font=("Arial", 14, "bold"), bg="lightgreen", fg="black",
    width=15, height=2
)
btn_open.pack(pady=10)

# Ảnh hiển thị
lbl_img = tk.Label(root, bg="#f0f8ff")
lbl_img.pack(pady=20)

# Kết quả dự đoán
lbl_result = tk.Label(
    root, text="Kết quả dự đoán: ", font=("Arial", 16),
    bg="#f0f8ff", fg="black"
)
lbl_result.pack(pady=15)

root.mainloop()
