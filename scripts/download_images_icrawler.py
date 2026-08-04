# scripts/download_images_icrawler.py
from icrawler.builtin import BingImageCrawler
import os

# change this list to your classes
CLASSES = ['buffalo','pig','lion','tiger','wild_boar','elephant','deer','nilgai','monkey']
OUT_ROOT = "data/yolo/raw_images"   # temporary raw images

os.makedirs(OUT_ROOT, exist_ok=True)

def download_for(cls, num=200):
    out = os.path.join(OUT_ROOT, cls)
    os.makedirs(out, exist_ok=True)
    crawler = BingImageCrawler(storage={'root_dir': out})
    crawler.crawl(keyword=cls, max_num=num)

if __name__ == "__main__":
    for cls in CLASSES:
        print("Downloading:", cls)
        download_for(cls, num=150)   # change num per class
