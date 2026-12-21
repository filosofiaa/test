
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from faiss.contrib.e_means import Emeans
from vvtk_quant import VVTK_QModel
from vvtk_quant.vq import vq_wrap


# ============================================================
# K-MEANS PTQ
# ============================================================

def quantize_kmeans_ptq(model, d=2, K=16):
    """
    Cuantización vectorial K-means mediante VVTK.
    Se cuantifican todas las capas Linear.
    """

    model_q = copy.deepcopy(model)

    vq_wrap(
        model_q,
        d=d,
        K=K,
        mode="hard"
    )

    model_q.eval()

    return model_q

def prepare_kmeans_qat(model, d=2, K=16):

    """
    K-means QAT mediante VVTK.

    K-means inicializa el codebook.
    Las asignaciones se recalculan en cada forward.
    Los pesos se entrenan mediante STE.
    """

    model_q = copy.deepcopy(model)

    vq_wrap(
        model_q,
        d=d,
        K=K,
        mode="ste"
    )

    return model_q

# ============================================================
# E-MEANS DINÁMICO PTQ Y QAT
# ============================================================

from vq_emeans import emeans_wrap, VQLinear

def prepare_emeans_dynamic(model, d=2, K=16, nepochs=5):
    """
    E-means dinámico mediante FAISS.

    El codebook se inicializa mediante FAISS E-means.
    Las asignaciones se recalculan en cada forward.
    Los pesos se entrenan mediante STE durante QAT.
    """
    model_q = copy.deepcopy(model)
    emeans_wrap(model_q,d=d,K=K,nepochs=nepochs,mode="ste")
    return model_q

def prepare_softlloyd(model, bits=4):
    model_q = copy.deepcopy(model)

    model_q = VVTK_QModel(
        model_q,
        b=bits,
        module_types=[nn.Linear],
        temp=2.0,
        mode="hard"
    )
    model_q.calibrate_quant(method="lloyd")
    model_q.eval()

    return model_q


def prepare_softlloyd_qat(model, bits=4):
    model_q = copy.deepcopy(model)

    model_q = VVTK_QModel(
        model_q,
        b=bits,
        module_types=[nn.Linear],
        temp=2.0,
        mode="soft"
    )
    model_q.calibrate_quant(method="lloyd")

    return model_q

def prepare_vq_lloyd(model, d=2, K=16, mode="ste", tau=2.0):
    """
    VQ-Lloyd, Soft-VQ-Lloyd o Soft-VQ-Lloyd con annealing.
    Codebook inicializado mediante Generalized Lloyd.
    """
    model_q = copy.deepcopy(model)
    emeans_wrap(model_q, d=d,K=K,init="lloyd",mode=mode,tau=tau)
    return model_q

def update_vq_temperature(model, temperature):
    """Actualiza la temperatura de todas las capas VQLinear."""
    for module in model.modules():
        if isinstance(module, VQLinear):
            module.tau = float(temperature)


# ============================================================
# ENTRENAMIENTO QAT
# ============================================================

"""
Utiliza modo hard durante la cuantización forward y lo entrena mediante estimador de gradiente STE (backward)
Los pesos originales son entrenables, pero el codebook permanece fijo.
"""

def train_vector_qat(
    model,
    train_ids,
    val_ids,
    lm_batch,
    lm_eval,
    cosine,
    device,
    steps=600,
    lr=3e-4,
    weight_decay=0.0,
    log_every=100,
    batch_size=64,
    context=256,
    seed=0,
    softlloyd=False,
    temp_start=2.0,
    temp_end=0.1,
    vq_annealing=False
):

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.95),
        weight_decay=weight_decay
    )

    scheduler = cosine(
        optimizer,
        steps,
        warmup=min(200, steps // 10)
    )

    generator = torch.Generator().manual_seed(seed)

    curve = []

    for step in range(steps):

        model.train()

        # Annealing de temperatura para Soft-Lloyd
        if softlloyd:
            temperature = temp_start * (temp_end / temp_start) ** (step / max(steps - 1, 1))
            model.update_temp(temperature)

        if vq_annealing:
            temperature = temp_start * (temp_end / temp_start) ** (step / max(steps - 1, 1))
            update_vq_temperature(model, temperature)

        x, y = lm_batch(
            train_ids,
            batch_size,
            context,
            generator)

        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda"):

            loss = F.cross_entropy(
                model(x).flatten(0, 1).float(),
                y.flatten())

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0)

        optimizer.step()
        scheduler.step()

        if (step + 1) % log_every == 0 or step + 1 == steps:

            val_loss = lm_eval(
                model,
                val_ids,
                ctx=context)

            curve.append((step + 1, val_loss))

            print(
                f"step {step + 1:4d}/{steps} "
                f"train {loss.item():.3f} "
                f"val {val_loss:.3f}")

    return curve

# ============================================================
# CONTEO DE CAPAS CUANTIZADAS
# ============================================================

def count_vector_layers(model, method):

    if method == "emeans":
        return sum(
            isinstance(m, EmeansQATLinear)
            for m in model.modules()
        )

    if method in ("kmeans", "softlloyd"):
        return sum(
            isinstance(m, nn.Linear)
            for m in model.modules()
        )

    raise ValueError(f"Método desconocido: {method}")
