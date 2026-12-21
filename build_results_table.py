
import csv
import os

SCALAR_CSV = "results/scalar/scalar_results.csv"
VECTOR_CSV = "results/vector/vector_results.csv"
VECTOR_LLOYD_CSV = "results/vector/vector_lloyd_new.csv"

OUTPUT_CSV = "results/combined_results.csv"
OUTPUT_MD = "results/combined_results.md"

TRAINING_STEPS = 600

# Definición de los experimentos que queremos comparar.
# Los resultados que todavía no existan aparecerán vacíos.
experiments = [
    # Referencia
    ("Referencia", "FP32", 32, "No", 0, "No", "fp32"),

    # Cuantización escalar
    ("Escalar", "INT8", 8, "No", 0, "No", "int8"),
    ("Escalar", "INT4 NF4", 4, "No", 0, "No", "nf4"),
    ("Escalar", "INT4 FP4", 4, "No", 0, "No", "fp4"),

    # K-means
    ("Vectorial", "K-means PTQ", 2, "No", 0, "Sí", "kmeans_ptq"),
    ("Vectorial", "K-means QAT", 2, "Sí", TRAINING_STEPS, "Sí", "kmeans_qat"),

    # E-means
    ("Vectorial", "E-means PTQ", 2, "No", 0, "No", "emeans_ptq"),
    ("Vectorial", "E-means QAT", 2, "Sí", TRAINING_STEPS, "No", "emeans_qat"),

    # Generalized Lloyd / Soft-VQ-Lloyd
    ("Vectorial", "VQ-Lloyd QAT", 2, "Sí", TRAINING_STEPS, "Sí", "vq_lloyd_qat"),
    ("Vectorial", "Soft-VQ-Lloyd QAT", 2, "No", TRAINING_STEPS, "Sí", "softvq_lloyd_qat"),
    ("Vectorial", "Soft-VQ-Lloyd annealing QAT", 2, "No", TRAINING_STEPS, "Sí", "softvq_lloyd_annealing"),
]

# Soft-Lloyd: comparar diferentes tasas de cuantización.
for bits in [8, 7, 6, 5, 4, 3, 2]:
    experiments.append((
        "Escalar",
        f"Soft-Lloyd PTQ ({bits} bits)",
        bits,
        "No",
        0,
        "No",
        f"softlloyd_ptq_{bits}bit"
    ))

    experiments.append((
        "Escalar",
        f"Soft-Lloyd QAT ({bits} bits)",
        bits,
        "No",
        TRAINING_STEPS,
        "No",
        f"softlloyd_qat_{bits}bit"
    ))


def read_results(path):
    if not os.path.exists(path):
        return {}

    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        return {
            row["method"]: row
            for row in reader
        }


scalar_results = read_results(SCALAR_CSV)
vector_results = read_results(VECTOR_CSV)
vector_results.update(read_results(VECTOR_LLOYD_CSV))

all_results = {}
all_results.update(scalar_results)
all_results.update(vector_results)

columns = [
    "block",
    "method",
    "bits_per_parameter",
    "STE",
    "steps",
    "K-means",
    "val_loss"
]

rows = []

for block, name, bits, ste, steps, kmeans, key in experiments:
    result = all_results.get(key, {})

    loss = result.get("val_loss", "")

    rows.append({
        "block": block,
        "method": name,
        "bits_per_parameter": bits,
        "STE": ste,
        "steps": steps,
        "K-means": kmeans,
        "val_loss": loss
    })


# Guardar CSV
os.makedirs("results", exist_ok=True)

with open(OUTPUT_CSV, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)


# Guardar también una versión Markdown
table_rows = [
    [str(row[col]) if row[col] != "" else "—" for col in columns]
    for row in rows
]

widths = [
    max(
        len(columns[i]),
        max(len(row[i]) for row in table_rows)
    )
    for i in range(len(columns))
]

def format_row(values):
    return "| " + " | ".join(
        str(value).ljust(widths[i])
        for i, value in enumerate(values)
    ) + " |"

with open(OUTPUT_MD, "w") as f:
    f.write(format_row(columns) + "\n")
    f.write("|-" + "-|-".join("-" * width for width in widths) + "-|\n")

    for row in table_rows:
        f.write(format_row(row) + "\n")

# Mostrar tabla alineada en terminal
print("\n" + format_row(columns))
print("|-" + "-|-".join("-" * width for width in widths) + "-|")

for row in table_rows:
    print(format_row(row))

print(f"Tabla CSV guardada en: {OUTPUT_CSV}")
print(f"Tabla Markdown guardada en: {OUTPUT_MD}")