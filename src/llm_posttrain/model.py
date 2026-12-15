"""module to load the model onto the computer with torch"""

from pathlib import Path

from transformers import AutoModelForCausalLM, PreTrainedModel


def load_model(weights_path: Path) -> PreTrainedModel:
    model = AutoModelForCausalLM.from_pretrained(weights_path)
    return model
