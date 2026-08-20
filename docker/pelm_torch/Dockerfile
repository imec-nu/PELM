#---
# name: pelm_torch
# depends: [pytorch:2.8]
#---

ARG BASE_IMAGE
FROM ${BASE_IMAGE}

RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    onnx==1.18.0 \
    cmake==3.31.6 \
    transformers==4.53.2 \
    datasets==4.0.0 \
    accelerate==1.8.1 \
    tiktoken==0.11.0 \
    blobfile==3.0.0 \
    tqdm==4.67.1 \
    sentencepiece==0.2.1 \
    protobuf==6.31.1
