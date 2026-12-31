from pathlib import Path
import csv
import random

root = Path("data/external_datasets/icar_rice_maize/Maize/Insect-pests")
output = Path("reports/icar_maize_pest_visual_audit.csv")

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
            "source_class": folder.name,
            "data_type": (
                "Symptom images"
                if "FAW_symptoms" in folder.name
                else "Insect/pest images"
            ),
            "visual_relevance": "Preliminary screening only",
            "image_quality": "Not individually assessed",
            "expert_verified": "No",
            "review_notes": "Expert confirmation required"
        })

with output.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("Records:", len(rows))
print("Saved:", output)