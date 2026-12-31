from pathlib import Path
from PIL import Image, ImageDraw
import random
import math

root = Path("data/external_datasets/icar_rice_maize/Maize/Insect-pests")

random.seed(42)
selected = []

for folder in sorted(root.iterdir()):
    if folder.is_dir():
        images = sorted(folder.glob("*.Jpg"))
        chosen = random.sample(images, min(10, len(images)))
        selected.extend(chosen)

width, height = 220, 190
columns = 5
rows = math.ceil(len(selected) / columns)

sheet = Image.new(
    "RGB",
    (columns * width, rows * height),
    "white"
)

draw = ImageDraw.Draw(sheet)

for i, path in enumerate(selected):
    image = Image.open(path).convert("RGB")
    image.thumbnail((210, 145))

    x = (i % columns) * width
    y = (i // columns) * height

    sheet.paste(image, (x + 5, y + 5))
    draw.text((x + 5, y + 155), path.parent.name[:28], fill="black")
    draw.text((x + 5, y + 172), path.name[:28], fill="black")

output = Path("reports/icar_maize_pest_contact_sheet.jpg")
sheet.save(output, quality=90)

print("Images selected:", len(selected))
print("Saved:", output)