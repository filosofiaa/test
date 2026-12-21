
from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CURVES = ROOT / "results" / "curves" / "vector"
OUT = ROOT / "results"

# Curvas de los cinco experimentos.
FILES = {
    "E-means QAT": CURVES / "emeans_qat.csv",
    "Soft-Lloyd QAT (2 bits)": CURVES / "softlloyd_qat_2bit.csv",
    "VQ-Lloyd QAT": CURVES / "vq_lloyd_qat.csv",
    "Soft-VQ-Lloyd QAT": CURVES / "softvq_lloyd_qat.csv",
    "Soft-VQ-Lloyd annealing QAT": CURVES / "softvq_lloyd_annealing.csv",
}


def read_curve(path):
    if not path.exists():
        raise FileNotFoundError(
            f"No se encuentra la curva: {path}\n"
            "Comprueba que el experimento se haya ejecutado."
        )

    with open(path, newline="") as f:
        return {
            int(row["step"]): float(row["val_loss"])
            for row in csv.DictReader(f)
        }


curves = {
    name: read_curve(path)
    for name, path in FILES.items()
}

# Utilizar únicamente los pasos disponibles en todas las curvas.
common_steps = set.intersection(
    *(set(curve.keys()) for curve in curves.values())
)

steps = sorted(common_steps)

if not steps:
    raise ValueError("No hay pasos de evaluación comunes entre las curvas.")

values = {
    name: [curve[step] for step in steps]
    for name, curve in curves.items()
}

# ------------------------------------------------------------
# TABLA CSV
# ------------------------------------------------------------

csv_path = OUT / "vector_qat_comparison.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)

    writer.writerow(["step", *curves.keys()])

    for i, step in enumerate(steps):
        writer.writerow([
            step,
            *[values[name][i] for name in curves]
        ])

# ------------------------------------------------------------
# TABLA MARKDOWN
# ------------------------------------------------------------

md_path = OUT / "vector_qat_comparison.md"

with open(md_path, "w") as f:
    f.write("# Comparación de cuantización QAT\n\n")
    f.write("| Step | " + " | ".join(curves.keys()) + " |\n")
    f.write("|---:|" + "---:|" * len(curves) + "\n")

    for i, step in enumerate(steps):
        row = [str(step)]

        for name in curves:
            row.append(f"{values[name][i]:.6f}")

        f.write("| " + " | ".join(row) + " |\n")

# ------------------------------------------------------------
# GRÁFICA
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(11, 6))

markers = ["o", "s", "^", "D", "v"]

for i, (name, curve_values) in enumerate(values.items()):
    ax.plot(
        steps,
        curve_values,
        marker=markers[i],
        markersize=5,
        linewidth=2,
        label=name
    )

ax.set_title("Comparación de cuantización QAT")
ax.set_xlabel("Pasos de entrenamiento")
ax.set_ylabel("Validation loss")

ax.set_xticks(steps)
ax.grid(True, linestyle="--", alpha=0.3)
ax.legend()

fig.tight_layout()

png_path = OUT / "vector_qat_comparison.png"
fig.savefig(png_path, dpi=300)
plt.close(fig)

print(f"CSV: {csv_path}")
print(f"Markdown: {md_path}")
print(f"Gráfica: {png_path}")
