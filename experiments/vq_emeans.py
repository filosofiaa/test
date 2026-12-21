"""
Dynamic E-means vector quantization of neural network weights.

Each weight matrix W (out, in) is divided into groups of d consecutive
weights along the input dimension.

Each group is assigned to its nearest codeword in a codebook initialized
using FAISS E-means.

The codebook is fixed after initialization, while assignments are
recomputed dynamically at every forward pass.

Quantization modes:
    "ste"   Hard nearest-codeword forward pass with straight-through gradients.
    "soft"  Soft assignment using a temperature parameter.
    "hard"  Hard nearest-codeword assignment without gradients.
    "fp"    Full-precision weights.

The codebook is not trainable.

Nominal storage:
    log2(K) / d bits per weight,
    plus the codebook storage overhead.
"""
import math

import torch
import torch.nn.functional as F
import numpy as np
from faiss.contrib.e_means import Emeans
import faiss


def groups(w, d):
    """(out, in) -> (out * in/d, d). in must be divisible by d."""
    assert w.shape[-1] % d == 0, f"input dimension {w.shape[-1]} not divisible by d={d}"
    return w.reshape(-1, d)


@torch.no_grad()
def emeans(x, K, nepochs=5):
    """E-means initialization using FAISS. Returns the codebook (K, d)."""
    x_np = np.ascontiguousarray(
        x.detach().cpu().numpy(),
        dtype=np.float32
    )

    x_faiss = torch.from_numpy(x_np)
    em = Emeans(x.shape[1], K, nepochs=nepochs)
    centroids, labels = em.train(x_faiss)

    return torch.as_tensor(centroids,dtype=x.dtype,device=x.device)

@torch.no_grad()
def lloyd(x, K, niter=25):
    """
    Inicialización del codebook mediante Generalized Lloyd
    (algoritmo iterativo de asignación y actualización de centroides).
    """
    x_np = np.ascontiguousarray(
        x.detach().cpu().numpy(),
        dtype=np.float32
    )

    km = faiss.Kmeans(
        x.shape[1],
        K,
        niter=niter,
        nredo=1,
        verbose=False,
        seed=0
    )
    km.train(x_np)

    centroids = km.centroids.reshape(K, x.shape[1])

    return torch.as_tensor(
        centroids,
        dtype=x.dtype,
        device=x.device
    )

@torch.no_grad()
def assign(x, c, chunk=65536):
    """Index of the nearest codeword for every row of x."""
    out = []
    for i in range(0, x.shape[0], chunk):
        out.append(torch.cdist(x[i:i + chunk], c).argmin(1))
    return torch.cat(out)


def vq_mse(w, c, d):
    x = groups(w.detach().float(), d)
    return float((x - c[assign(x, c)]).pow(2).mean())


def bits_per_weight(numel, K, d, codebook_bits=32):
    return math.log2(K) / d + K * d * codebook_bits / numel


class VQLinear(torch.nn.Linear):
    """QAT usando también E-means"""
    def __init__(
    self,
    module,
    d=2,
    K=16,
    mode="ste",
    tau=2.0,
    anchor_lambda=0.0,
    nepochs=5,
    init="emeans"):
        torch.nn.Linear.__init__(self, module.in_features, module.out_features, bias=module.bias is not None,
                                 device=module.weight.device, dtype=module.weight.dtype)
        with torch.no_grad():
            self.weight.copy_(module.weight)
            if module.bias is not None:
                self.bias.copy_(module.bias)
        self.d, self.K, self.mode, self.tau, self.anchor_lambda = d, K, mode, float(tau), float(anchor_lambda)
        x_init = groups(self.weight.detach().float(), d)
        if init == "emeans":
            codebook = emeans(x_init, K, nepochs=nepochs)
        elif init == "lloyd":
            codebook = lloyd(x_init, K)
        else:
            raise ValueError(f"Inicialización desconocida: {init}")
        self.register_buffer("codebook", codebook)
        self.last_anchor = None

    @torch.no_grad()
    def scale(self):
        """Typical distance between neighbouring codewords: tau and the anchor are measured in its units."""
        D = torch.cdist(self.codebook, self.codebook) + torch.eye(self.K, device=self.codebook.device) * 1e9
        return D.min(1).values.mean().clamp_min(1e-12)

    def qweight(self):
        x = groups(self.weight, self.d)
        c = self.codebook
        mode = "hard" if (not self.training and self.mode != "fp") else self.mode
        if mode == "fp":
            return self.weight
        idx = assign(x.detach(), c)
        hard = c[idx]
        if mode == "hard":
            return hard.view_as(self.weight)
        s = self.scale()
        if mode == "ste":
            xq = x + (hard - x).detach()
        else:   # soft assignment, tau in units of s^2
            logits = -torch.cdist(x, c).pow(2) / (self.tau * s * s)
            xq = F.softmax(logits, -1) @ c
        a = ((x - hard.detach()) / s).pow(2).sum(1).mean()          # anchor: distance to the nearest codeword
        self.last_anchor = a.detach()
        self._pending_anchor = self.anchor_lambda * a if self.anchor_lambda else None   # see vq_anchor_loss
        return xq.view_as(self.weight)

    def forward(self, x):
        return F.linear(x, self.qweight(), self.bias)

    def extra_repr(self):
        return super().extra_repr() + f", VQ d={self.d} K={self.K} mode={self.mode} tau={self.tau:g}"


def emeans_wrap(
    model,
    d=2,
    K=16,
    nepochs=5,
    skip=(),
    init="emeans",
    **kw
):
    """Sustituye las capas Linear por capas de cuantización vectorial."""

    layers = []

    for name, m in list(model.named_modules()):

        if (type(m) is torch.nn.Linear
            and not any(s in name for s in skip)
            and m.in_features % d == 0):
            q = VQLinear(m,d=d,K=K,nepochs=nepochs,init=init,**kw)
            parent = model
            path = name.split(".")
            for p in path[:-1]:
                parent = getattr(parent, p)
            setattr(parent, path[-1], q)
            layers.append(q)
    return layers

def vq_anchor_loss(layers):
    """Sum of lambda*A over the VQ layers of the last forward (add it to the training loss)."""
    terms = [l._pending_anchor for l in layers if getattr(l, "_pending_anchor", None) is not None]
    return sum(terms) if terms else 0.0
