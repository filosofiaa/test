
import os
import sys
import csv
import yaml
import random
import argparse
import torch
import copy
import math
import matplotlib.pyplot as plt
from pathlib import Path

# Raíz del repositorio: carpeta que contiene examples/, experiments/ y results/
ROOT_DIR = Path(__file__).resolve().parents[1]

# Permitir importar módulos desde la raíz y desde experiments/
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "experiments"))

from examples.common_seq import (
    DEVICE,
    tiny_shakespeare,
    CharLM,
    lm_eval,
    lm_batch,
    cosine
)

from scalar_quantization import (
    quantize_scalar_model,
    count_quantized_layers
)

from vector_quantization import (
    quantize_kmeans_ptq,
    prepare_kmeans_qat,
    prepare_emeans_dynamic,
    prepare_softlloyd,
    prepare_softlloyd_qat,
    prepare_vq_lloyd,
    train_vector_qat
)

from examples.common_seq import (
    DEVICE,
    tiny_shakespeare,
    CharLM,
    lm_eval,
    lm_batch,
    cosine
)

from scalar_quantization import (
    quantize_scalar_model,
    count_quantized_layers
)

from vector_quantization import (
    quantize_kmeans_ptq,
    prepare_kmeans_qat,
    prepare_emeans_dynamic,
    prepare_softlloyd,
    prepare_softlloyd_qat,
    train_vector_qat
)


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_curve(path, curve):

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "val_loss"])
        writer.writerows(curve)


def save_results(results, csv_path):

    with open(csv_path, "w", newline="") as f:

        fieldnames = [
            "method",
            "bits_per_parameter",
            "val_loss",
            "quantized_layers"
        ]

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(results)

def plot_results(results, plot_path, family):

    import matplotlib.pyplot as plt

    # Agrupar resultados por método
    methods = {}

    for r in results:
        method = r["method"]

        methods.setdefault(method, {
            "bits": [],
            "losses": []
        })

        methods[method]["bits"].append(r["bits_per_parameter"])
        methods[method]["losses"].append(r["val_loss"])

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
    plt.title(f"{family.capitalize()} quantization - TinyLM")

    plt.grid(True, alpha=0.3)

    # Leyenda fuera del área de datos
    plt.legend(
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
        fontsize=8,
        title="Methods"
    )

    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

def run_scalar(model, cfg, train_ids, val_ids, ctx, curves_dir):

    results = []

    val_fp32 = lm_eval(model, val_ids, ctx=ctx)

    print(f"FP32: val_loss = {val_fp32:.6f}")

    results.append({
        "method": "fp32",
        "bits_per_parameter": 32,
        "val_loss": val_fp32,
        "quantized_layers": 0
    })

    save_curve(
        os.path.join(curves_dir, "fp32.csv"),
        [(0, val_fp32)]
    )

    for method in cfg["quantization"]["methods"]:

        print(f"\nCuantización escalar: {method}")

        model_q = quantize_scalar_model(model, method)
        model_q.eval()

        val_loss = lm_eval(model_q, val_ids, ctx=ctx)
        n_layers = count_quantized_layers(model_q, method)

        bits = 8 if method == "int8" else 4

        print(
            f"{method}: val_loss = {val_loss:.6f} "
            f"| capas cuantizadas = {n_layers}"
        )

        results.append({
            "method": method,
            "bits_per_parameter": bits,
            "val_loss": val_loss,
            "quantized_layers": n_layers
        })

        save_curve(
            os.path.join(curves_dir, f"{method}.csv"),
            [(0, val_loss)]
        )

        del model_q

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def run_vector(model, cfg, train_ids, val_ids, ctx, curves_dir):

    results = []

    training_cfg = cfg["training"]
    vector_cfg = cfg["quantization"]["vector"]

    d = vector_cfg["d"]
    K = vector_cfg["K"]
    nepochs = vector_cfg["nepochs"]
    bits_values = vector_cfg["bits"]
    methods = cfg["quantization"]["methods"]

    if isinstance(bits_values, int):
        bits_values = [bits_values]

    val_fp32 = lm_eval(model, val_ids, ctx=ctx)

    print(f"FP32: val_loss = {val_fp32:.6f}")

    results.append({
        "method": "fp32",
        "bits_per_parameter": 32,
        "val_loss": val_fp32,
        "quantized_layers": 0
    })

    save_curve(
        os.path.join(curves_dir, "fp32.csv"),
        [(0, val_fp32)]
    )

    # Número de capas Linear que se cuantizan en este modelo
    n_linear = sum(
        type(m) is torch.nn.Linear
        for m in model.modules()
    )

    methods_to_run = []

    for method in methods:
        if method.startswith("softlloyd"):
            for bit_value in bits_values:
                methods_to_run.append((method, bit_value))
        else:
            methods_to_run.append((method, int(round(math.log2(K) / d))))

    for method, bits in methods_to_run:

        print(f"\nCuantización vectorial: {method}")
        if method == "kmeans_ptq":

            model_q = quantize_kmeans_ptq(
                model,
                d=d,
                K=K
            )
            curve = None

        elif method == "kmeans_qat":

            model_q = prepare_kmeans_qat(
                model,
                d=d,
                K=K
            )

            curve = train_vector_qat(
                model_q,
                train_ids,
                val_ids,
                lm_batch,
                lm_eval,
                cosine,
                DEVICE,
                steps=training_cfg["steps"],
                lr=training_cfg["learning_rate"],
                weight_decay=training_cfg["weight_decay"],
                log_every=training_cfg["log_every"],
                batch_size=cfg["model"]["batch_size"],
                context=ctx,
                seed=cfg["experiment"]["seed"]
            )

        elif method == "emeans_ptq":

            model_q = prepare_emeans_dynamic(
                model,
                d=d,
                K=K,
                nepochs=nepochs
            )
            curve = None

        elif method == "emeans_qat":

            model_q = prepare_emeans_dynamic(
                model,
                d=d,
                K=K,
                nepochs=nepochs
            )

            curve = train_vector_qat(
                model_q,
                train_ids,
                val_ids,
                lm_batch,
                lm_eval,
                cosine,
                DEVICE,
                steps=training_cfg["steps"],
                lr=training_cfg["learning_rate"],
                weight_decay=training_cfg["weight_decay"],
                log_every=training_cfg["log_every"],
                batch_size=cfg["model"]["batch_size"],
                context=ctx,
                seed=cfg["experiment"]["seed"]
            )

        elif method in (
            "vq_lloyd_qat",
            "softvq_lloyd_qat",
            "softvq_lloyd_annealing"):

            if method == "vq_lloyd_qat":
                mode = "ste"
            else:
                mode = "soft"

            model_q = prepare_vq_lloyd(
                model,
                d=d,
                K=K,
                mode=mode,
                tau=2.0
            )

            curve = train_vector_qat(
                model_q,
                train_ids,
                val_ids,
                lm_batch,
                lm_eval,
                cosine,
                DEVICE,
                steps=training_cfg["steps"],
                lr=training_cfg["learning_rate"],
                weight_decay=training_cfg["weight_decay"],
                log_every=training_cfg["log_every"],
                batch_size=cfg["model"]["batch_size"],
                context=ctx,
                seed=cfg["experiment"]["seed"],
                vq_annealing=(
                    method == "softvq_lloyd_annealing"
                ),
                temp_start=2.0,
                temp_end=40.0
            )

        elif method == "softlloyd_ptq":

            model_q = prepare_softlloyd(
                model,
                bits=bits,
                mode="hard"
            )

            curve = None

        elif method == "softlloyd_qat":

            model_q = prepare_softlloyd_qat(
                model,
                bits=bits
            )

            curve = train_vector_qat(
                model_q,
                train_ids,
                val_ids,
                lm_batch,
                lm_eval,
                cosine,
                DEVICE,
                steps=training_cfg["steps"],
                lr=training_cfg["learning_rate"],
                weight_decay=training_cfg["weight_decay"],
                log_every=training_cfg["log_every"],
                batch_size=cfg["model"]["batch_size"],
                context=ctx,
                seed=cfg["experiment"]["seed"],
                softlloyd=True
            )

        else:
            raise ValueError(f"Método vectorial desconocido: {method}")
        result_name = (
            f"{method}_{bits}bit"
            if method.startswith("softlloyd")
            else method)
        model_q.eval()

        if curve is None:

            val_loss = lm_eval(model_q, val_ids, ctx=ctx)

            save_curve(
                os.path.join(curves_dir, f"{result_name}.csv"),
                [(0, val_loss)]
            )

        else:

            val_loss = curve[-1][1]

            save_curve(
                os.path.join(curves_dir, f"{result_name}.csv"),
                curve
            )

        print(
            f"{result_name}: val_loss = {val_loss:.6f} "
            f"| capas cuantizadas = {n_linear}"
        )

        results.append({
            "method": result_name,
            "bits_per_parameter": bits,
            "val_loss": val_loss,
            "quantized_layers": n_linear
        })

        del model_q

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return results


def main(config_path):

    config_path = Path(config_path)

    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["experiment"]["seed"])

    model_cfg = cfg["model"]
    ctx = model_cfg["context"]

    output_cfg = cfg["output"]
    csv_path = ROOT_DIR / output_cfg["csv"]
    curves_dir = ROOT_DIR / output_cfg["curves"]
    csv_path = str(csv_path)
    curves_dir = str(curves_dir)

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs(curves_dir, exist_ok=True)

    train_ids, val_ids, itos = tiny_shakespeare()

    model = CharLM(
        len(itos),
        d=model_cfg["dimension"],
        layers=model_cfg["layers"],
        heads=model_cfg["heads"]
    ).to(DEVICE)

    checkpoint = ROOT_DIR / "examples" / "out" / "charlm_fp32.pth"
    state = torch.load(
        checkpoint,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    family = cfg["quantization"]["family"]

    if family == "scalar":

        results = run_scalar(
            model,
            cfg,
            train_ids,
            val_ids,
            ctx,
            curves_dir
        )

    elif family == "vector":

        results = run_vector(
            model,
            cfg,
            train_ids,
            val_ids,
            ctx,
            curves_dir
        )

    else:
        raise ValueError(f"Familia desconocida: {family}")

    save_results(results, csv_path)

    plot_path = os.path.join(
        os.path.dirname(csv_path),
        f"{family}_quantization.png"
    )

    plot_results(results, plot_path, family)

    print("\nExperimento terminado.")
    print(f"Resultados: {csv_path}")
    print(f"Gráfica: {plot_path}")
    print(f"Curvas: {curves_dir}")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "config",
        type=str,
        help="Archivo YAML de configuración"
    )

    args = parser.parse_args()
    main(args.config)
