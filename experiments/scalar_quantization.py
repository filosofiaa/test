
import copy
import torch

from accelerate.utils import (
    BnbQuantizationConfig,
    load_and_quantize_model,
)


def quantize_scalar_model(model, method):
    """
    Cuantiza una copia del modelo TinyLM mediante bitsandbytes.

    Métodos disponibles:
        - int8
        - nf4
        - fp4

    Devuelve el modelo cuantizado.
    """

    # Copia del modelo entrenado, convertida a FP16 en CPU
    model_fp16 = copy.deepcopy(model).to(
        device="cpu",
        dtype=torch.float16)

    # Configuración según el método
    if method == "int8":

        quantization_config = BnbQuantizationConfig(
            load_in_8bit=True,
            torch_dtype=torch.float16,
            llm_int8_threshold=6.0,
            skip_modules=[])

    elif method in ("nf4", "fp4"):

        quantization_config = BnbQuantizationConfig(
            load_in_4bit=True,
            torch_dtype=torch.float16,
            bnb_4bit_quant_type=method,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=False,
            skip_modules=[])

    else:
        raise ValueError(f"Método de cuantización no reconocido: {method}")

    # Cuantización
    model_quantized = load_and_quantize_model(model_fp16,bnb_quantization_config=quantization_config)

    model_quantized.eval()

    return model_quantized

def count_quantized_layers(model, method):

    import bitsandbytes as bnb

    if method == "int8":
        layer_type = bnb.nn.Linear8bitLt

    elif method in ("nf4", "fp4"):
        layer_type = bnb.nn.Linear4bit

    else:
        raise ValueError(f"Método no reconocido: {method}")

    return sum(isinstance(module, layer_type) for module in model.modules())
