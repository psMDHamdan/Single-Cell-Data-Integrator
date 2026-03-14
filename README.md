# Single-Cell Data Integrator

A bioinformatics tool designed to integrate multiple single-cell RNA sequencing (scRNA-seq) datasets into a unified representation using Variational Autoencoders (VAEs).

## Features

- **Data Acquisition**: Download datasets directly from NCBI GEO.
- **Preprocessing**: Automated QC, normalization, and feature selection using Scanpy.
- **Integration**: Batch effect correction using a deep learning VAE approach.
- **Visualization**: Generate UMAP plots to evaluate integration quality.

## Installation

```bash
pip install -e .
```

## Usage

### 1. Download Data
```bash
sc-integrator intake GSE115189
```

### 2. Integrate Datasets
```bash
sc-integrator integrate data/GSE115189_processed.h5ad data/GSE123456_processed.h5ad --output integrated.h5ad
```

### 3. Visualize Results
```bash
sc-integrator plot integrated.h5ad --color batch --output-plot umap.png
```

## Architecture

The system uses a Variational Autoencoder to learn a low-dimensional latent space where biologically similar cells from different batches are aligned. The model minimizes both reconstruction loss and KL-divergence to ensure a smooth, meaningful latent representation.
