import scanpy as sc
import matplotlib.pyplot as plt
import anndata as ad
import os

def plot_umap(adata, color=['batch'], title="UMAP", save_path=None):
    """
    Plots UMAP of the AnnData object.
    """
    sc.pp.neighbors(adata, use_rep='X_latent') # Assumes latent space is in X_latent
    sc.tl.umap(adata)
    
    fig = sc.pl.umap(adata, color=color, title=title, show=False, return_fig=True)
    
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    
    plt.close(fig)

def run_clustering(adata, resolution=0.5):
    """
    Performs clustering on the latent space.
    """
    sc.pp.neighbors(adata, use_rep='X_latent')
    sc.tl.leiden(adata, resolution=resolution)
    return adata
