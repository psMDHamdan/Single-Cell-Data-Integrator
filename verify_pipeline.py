import numpy as np
import anndata as ad
import scanpy as sc
import os
import torch
from sc_integrator.processing import preprocess_adata, merge_datasets
from sc_integrator.models import VAE, train_vae, get_latent_representation
from sc_integrator.utils import plot_umap

def create_synthetic_data(n_cells=200, n_genes=500):
    """Creates a small synthetic AnnData object."""
    X = np.random.poisson(lam=1.0, size=(n_cells, n_genes)).astype(np.float32)
    obs = ad.AnnData(X=X)
    obs.var_names = [f"gene_{i}" for i in range(n_genes)]
    obs.obs_names = [f"cell_{i}" for i in range(n_cells)]
    return obs

def test_pipeline():
    print("Creating synthetic data...")
    adata1 = create_synthetic_data()
    adata2 = create_synthetic_data()
    
    print("Preprocessing datasets...")
    adata1 = preprocess_adata(adata1, n_top_genes=100)
    adata2 = preprocess_adata(adata2, n_top_genes=100)
    
    print("Merging datasets...")
    combined = merge_datasets([adata1, adata2])
    
    print("Training VAE...")
    input_dim = combined.shape[1]
    model = VAE(input_dim, hidden_dim=32, latent_dim=5)
    
    data_train = combined.X
    model = train_vae(model, data_train, epochs=10, batch_size=32)
    
    print("Extracting latent representation...")
    latent = get_latent_representation(model, data_train)
    combined.obsm['X_latent'] = latent
    
    print("Generating UMAP...")
    plot_umap(combined, color=['batch'], title="Test UMAP", save_path="test_umap.png")
    
    print("Verification successful!")

if __name__ == "__main__":
    if not os.path.exists("test_output"):
        os.makedirs("test_output")
    os.chdir("test_output")
    test_pipeline()
