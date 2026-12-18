
import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parent

files = [
    ROOT_DIR / "results/scalar/scalar_results.csv",
    ROOT_DIR / "results/vector/vector_results.csv"
]

results = []

for file in files:
    with open(file, newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            results.append({
                "method": row["method"],
                "bits_per_parameter": float(row["bits_per_parameter"]),
                "val_loss": float(row["val_loss"])
            })

methods = {}

for result in results:
    method = result["method"]

    methods.setdefault(method, {
        "bits": [],
        "losses": []
    })

    methods[method]["bits"].append(result["bits_per_parameter"])
    methods[method]["losses"].append(result["val_loss"])

plt.figure(figsize=(11, 7))

markers = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]

for i, (method, values) in enumerate(methods.items()):
    plt.scatter(
        values["bits"],
        values["losses"],
        marker=markers[i % len(markers)],
        s=65,
        label=method
    )

plt.xlabel("Bits per parameter")
plt.ylabel("Validation loss")
plt.title("Combined quantization - TinyLM")
plt.grid(True, alpha=0.3)

plt.legend(
    bbox_to_anchor=(1.02, 1),
    loc="upper left",
    fontsize=8,
    title="Methods"
)

plt.tight_layout()

output_path = ROOT_DIR / "results/combined_quantization.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"Gráfica conjunta guardada en: {output_path}")