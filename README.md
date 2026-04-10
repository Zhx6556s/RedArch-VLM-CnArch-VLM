# RedArch-VLM: A Vision-Language Model for Handwritten Red Archive Text Recognition

[![Model Architecture](https://img.shields.io/badge/Model-Qwen3--VL--8B-blue)](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
[![Task](https://img.shields.io/badge/Task-Historical_Archive_OCR-green)]()

**RedArch-VLM** is a domain-specific Vision-Language Model optimized for recognizing handwritten Chinese historical archives (specifically "Red Archives" from modern Chinese history). It effectively tackles the challenges of complex layouts, mixed simplified/traditional characters, idiosyncratic handwriting, and severe historical noise.

This model is the official implementation of the paper: *"RedArch-VLM: A Vision-Language Model for Handwritten Red Archive Text Recognition"*.

## ⚠️ CRITICAL USAGE WARNING (Read Before Use)

**DO NOT use standard LLM/VLM generation pipelines (e.g., default Hugging Face `generate()` settings) with this model.** Because this task demands strict visual alignment (100% OCR fidelity) rather than creative text generation, standard generation features (like padding alignment and repetition penalties) will cause severe hallucinations and garbled outputs.

To reproduce our paper's performance (CER dropped from 491% to 11.78%), you **MUST** use our tailored `inference.py` script, which implements our proposed **Hallucination Suppression Strategies**:
1. **Physical Masking of Padding Contamination:** Enforces `Batch Size = 1` and `padding_side = 'left'`.
2. **Unbiased Softmax Mapping:** Strictly removes `repetition_penalty` to allow natural historical text repetition.
3. **Negative Prompt Constraints:** Strips the model's conversational persona to truncate redundant text spaces.

## 🚀 Quick Start

### 1. Install Dependencies
Ensure you have PyTorch installed, then install the required libraries:
```bash
pip install torch torchvision transformers pillow accelerate qwen-vl-utils