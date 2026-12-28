from PIL import Image
from pathlib import Path
from collections import Counter

folder = Path("data/external_datasets/digigreen/images")
modes = Counter()

for file in folder.glob("*.jpg"):
    with Image.open(file) as img:
        modes[img.mode] += 1

print("Image colour modes:")
for mode, count in modes.items():
    print(f"{mode}: {count}")
