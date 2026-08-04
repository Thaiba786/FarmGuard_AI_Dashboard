# scripts/auto_label_full_image.py
import os

BASE_DIR = r"data/yolo/raw_images"
classes = ['buffalo','pig','lion','tiger','wild_boar','elephant','deer','nilgai','monkey']
label_map = {name: i for i, name in enumerate(classes)}

for cls in classes:
    folder = os.path.join(BASE_DIR, cls)
    if not os.path.isdir(folder):
        print("Missing folder:", folder)
        continue
    for fname in os.listdir(folder):
        if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(folder, fname)
            txt_path = os.path.splitext(img_path)[0] + '.txt'
            # write one line: class_id x_center y_center width height (full image)
            with open(txt_path, 'w') as f:
                f.write(f"{label_map[cls]} 0.5 0.5 1.0 1.0\n")

print("✅ Auto-labeling complete! Each image now has a YOLO label file.")
