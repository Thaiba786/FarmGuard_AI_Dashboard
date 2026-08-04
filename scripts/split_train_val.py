import os
import random
import shutil

# --- Paths ---
base = "data/yolo/raw_images"
out_train = "data/yolo/train"
out_val = "data/yolo/val"

split_ratio = 0.8  # 80% train, 20% val

classes = [d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))]
for cls in classes:
    src_dir = os.path.join(base, cls)
    imgs = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg','.jpeg','.png'))]
    if not imgs:
        print(f"⚠️ No images found for class '{cls}', skipping")
        continue

    random.shuffle(imgs)
    split_idx = int(len(imgs) * split_ratio)
    train_imgs = imgs[:split_idx]
    val_imgs = imgs[split_idx:]

    for subset, files in [('train', train_imgs), ('val', val_imgs)]:
        dest_img_dir = os.path.join("data/yolo", subset, "images", cls)
        dest_lbl_dir = os.path.join("data/yolo", subset, "labels", cls)
        os.makedirs(dest_img_dir, exist_ok=True)
        os.makedirs(dest_lbl_dir, exist_ok=True)

        for f in files:
            img_src = os.path.join(src_dir, f)
            lbl_src = os.path.splitext(img_src)[0] + '.txt'
            shutil.copy(img_src, dest_img_dir)
            if os.path.exists(lbl_src):
                shutil.copy(lbl_src, dest_lbl_dir)

print("✅ Split complete — data/yolo/train and data/yolo/val created.")
