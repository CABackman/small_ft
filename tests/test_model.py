import os
from pathlib import Path

import pytest
from transformers import PreTrainedTokenizerBase

from llm_posttrain import load_weights