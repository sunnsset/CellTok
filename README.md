# CellTok: Early-Fusion Multimodal Large Language Model for Single-Cell Transcriptomics via Tokenization

This repository contains the official code for our work **CellTok**, an early-fusion multimodal large language model designed for **single-cell transcriptomics**. We propose a unified token-based representation of cells to enable versatile downstream applications, including cell-level tasks, population-level tasks and interactive Q&A.

![Overview](figure/Fig1.png) 

---

## 🔧 Environment Setup

- **Python version**: 3.12.0

To install the required packages, run:

```bash
pip install -r requirements.txt
````

---

## 📚 Tutorials

All tutorials are located in the `tutorials/` directory.

These include:

* **get_codebook**: Tokenize gene expression data into cell codes.
* **process_dataset**:  Construct training & testing datasets using the tokenized cell tokens from tutorial 1.
* **annotation_with_pretrained_celltok**: Example scripts for single-cell annotation.
* **generation_with_pretrained_celltok**: Example scripts for single-cell generation.
* **finetune_for_specific_task**: The way to finetune CellTok-base for your own task. And the finetuned model can then be used following tutorial 3/4/6/7/8.
* **population annotation**: Example scripts for population-level annotation.
* **CCC_analysis**: Example scripts for CCC analysis.
* **interactive_Q&A**: The way to conduct interactive Q&A with CellTok.

Complete datasets and model checkpoints will be uploaded to a shared drive.

---

Stay tuned!
