from pathlib import Path
import csv
import random

root = Path("data/external_datasets/icar_rice_maize/Maize/Disease")
output = Path("reports/icar_maize_disease_visual_audit.csv")

random.seed(42)
rows = []

for folder in sorted(root.iterdir()):
    if not folder.is_dir():
        continue

    images = sorted(folder.glob("*.Jpg"))
    selected = random.sample(images, min(10, len(images)))

    for image in selected:
        rows.append({
            "image_file": str(image),
            "disease_class": folder.name,
            "visual_relevance": "Preliminary screening only",
            "image_quality": "Not individually assessed",
            "expert_verified": "No",
            "review_notes": "Contact sheet sample; expert confirmation required"
        })

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Records:", len(rows))
print("Saved:", output)