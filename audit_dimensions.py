from PIL import Image
from pathlib import Path

folder = Path("data/external_datasets/digigreen/images")
data = []

for file in folder.glob("*.jpg"):
    with Image.open(file) as img:
        data.append((file.name, img.width, img.height, img.width * img.height))

print("Smallest images:")
for item in sorted(data, key=lambda x: x[3])[:10]:
    print(item)

print("\nLargest images:")
for item in sorted(data, key=lambda x: x[3], reverse=True)[:10]:
    print(item)
