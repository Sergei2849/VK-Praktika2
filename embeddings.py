from functools import cached_property

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class Encoder:
    @cached_property
    def tokenizer(self):
        path = hf_hub_download(MODEL, "tokenizer.json", revision=REVISION)
        tokenizer = Tokenizer.from_file(path)
        tokenizer.enable_truncation(max_length=512)
        tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        return tokenizer

    @cached_property
    def session(self):
        path = hf_hub_download(MODEL, "onnx/model.onnx", revision=REVISION)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        return ort.InferenceSession(path, options, providers=["CPUExecutionProvider"])

    def encode(self, texts, prefix):
        vectors = []
        for start in range(0, len(texts), 8):
            batch = self.tokenizer.encode_batch(
                [f"{prefix}: {text}" for text in texts[start:start + 8]]
            )
            ids = np.array([item.ids for item in batch], dtype=np.int64)
            mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
            token_types = np.array([item.type_ids for item in batch], dtype=np.int64)
            hidden = self.session.run(["last_hidden_state"], {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": token_types,
            })[0]
            pooled = (hidden * mask[..., None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
            vectors.extend((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist())
        return vectors


def vector_literal(vector):
    return "[" + ",".join(map(str, vector)) + "]"
