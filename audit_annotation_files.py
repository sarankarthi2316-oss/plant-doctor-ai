from pathlib import Path
import pandas as pd

root = Path("data/external_datasets/digigreen")
df = pd.read_csv(root / "annotations.csv")

annotated = set(df["image_file"].dropna())
actual = {
    "images/" + f.name
    for f in (root / "images").glob("*.jpg")
}

print("Unique annotated images:", len(annotated))
print("Actual JPG images:", len(actual))
print("Annotations without images:", len(annotated - actual))
print("Images without annotations:", len(actual - annotated))
