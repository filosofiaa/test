from pathlib import Path
import csv
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
CURVES = ROOT / "results" / "curves" / "vector"
OUT = ROOT / "results"

FILES = {
    "E-means QAT": CURVES / "emeans_qat.csv",
    "Soft-Lloyd QAT": CURVES / "softlloyd_qat_2bit.csv",
}

# Pérdidas de validación antes de QAT (PTQ)
INITIAL = {
    "E-means QAT": 1.6320576608180999,
    "Soft-Lloyd QAT": 1.6852003544569016,
}


def read_curve(path):
    with open(path, newline="") as f:
        return {
            int(row["step"]): float(row["val_loss"])
            for row in csv.DictReader(f)
        }


curves = {name: read_curve(path) for name, path in FILES.items()}

# Comprobar que ambas curvas contienen los mismos pasos
steps = sorted(curves["E-means QAT"])
if steps != sorted(curves["Soft-Lloyd QAT"]):
    raise ValueError("Las curvas no contienen los mismos pasos de evaluación.")

# Añadir el punto inicial PTQ en el paso 0
all_steps = [0] + steps

values = {
    name: [INITIAL[name]] + [curve[s] for s in steps]
    for name, curve in curves.items()
}

# ------------------------------------------------------------
# TABLA CSV
# ------------------------------------------------------------

csv_path = OUT / "emeans_vs_softlloyd_2bit.csv"

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "step",
        "phase",
        "emeans_val_loss",
        "softlloyd_val_loss",
    ])

    for i, step in enumerate(all_steps):
        phase = "PTQ inicial" if step == 0 else "QAT"
        writer.writerow([
            step,
            phase,
            values["E-means QAT"][i],
            values["Soft-Lloyd QAT"][i],
        ])

# ------------------------------------------------------------
# TABLA MARKDOWN
# ------------------------------------------------------------

md_path = OUT / "emeans_vs_softlloyd_2bit.md"

with open(md_path, "w") as f:
    f.write("# E-means QAT vs Soft-Lloyd QAT (2 bits)\n\n")
    f.write("| Step | Phase | E-means QAT | Soft-Lloyd QAT |\n")
    f.write("|---:|---|---:|---:|\n")

    for i, step in enumerate(all_steps):
        phase = "PTQ inicial" if step == 0 else "QAT"
        f.write(
            f"| {step} | {phase} | "
            f"{values['E-means QAT'][i]:.6f} | "
            f"{values['Soft-Lloyd QAT'][i]:.6f} |\n"
        )

# ------------------------------------------------------------
# GRÁFICA
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 5.5))

ax.plot(
    all_steps,
    values["E-means QAT"],
    marker="o",
    markersize=6,
    linewidth=2.2,
    label="E-means QAT (2 bits)",
)

ax.plot(
    all_steps,
    values["Soft-Lloyd QAT"],
    marker="s",
    markersize=6,
    linewidth=2.2,
    label="Soft-Lloyd QAT (2 bits)",
)

ax.set_title("Val_loss evolution: E-Means QAT vs Soft-Lloyd QAT")
ax.set_xlabel("Steps")
ax.set_ylabel("Validation loss")

ax.set_xticks(all_steps)
ax.set_xlim(0, 600)
ax.grid(True, linestyle="--", alpha=0.3)

ax.legend()
fig.tight_layout()

png_path = OUT / "emeans_vs_softlloyd_2bit.png"
fig.savefig(png_path, dpi=300)
plt.close(fig)

print(f"Gráfica: {png_path}")