import os
import shutil
from sklearn.model_selection import train_test_split
 
DATA_DIR = "../../data/starwars/raw"
OUTPUT_DIR = "../../data/starwars/prepared"
 
for split in ["train", "val"]:
    for cls in os.listdir(DATA_DIR):
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)
 
TRAIN_RATIO = 0.8
 
for class_name in os.listdir(DATA_DIR):

    class_path = os.path.join(DATA_DIR, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)

    train_imgs, val_imgs = train_test_split(
        images,
        test_size=1 - TRAIN_RATIO,
        random_state=42
    )

    def copy_files(files, split):
        for f in files:
            src = os.path.join(class_path, f)
            dst = os.path.join(OUTPUT_DIR, split, class_name, f)
            shutil.copy2(src, dst)

    copy_files(train_imgs, "train")
    copy_files(val_imgs, "val")

print("Dataset split completed!")