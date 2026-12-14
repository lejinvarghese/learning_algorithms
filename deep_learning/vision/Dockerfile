# Dockerfile for RunPod FLUX LoRA Training
FROM runpod/pytorch:2.1.0-py3.10-cuda12.1.0-devel-ubuntu22.04

# Set working directory
WORKDIR /workspace

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    curl \
    jq \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt /workspace/

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir google-cloud-storage

# Copy source code
COPY . /workspace/

# Make setup script executable
RUN chmod +x setup_cloud.sh

# Create necessary directories
RUN mkdir -p /workspace/data/raw && \
    mkdir -p /workspace/data/train && \
    mkdir -p /workspace/outputs/checkpoints && \
    mkdir -p /workspace/outputs/validation

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV HF_HOME=/workspace/.cache/huggingface

# Default command
CMD ["/bin/bash"]
