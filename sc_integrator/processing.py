import scanpy as sc
import anndata as ad
import numpy as np

def preprocess_adata(adata, min_genes=200, min_cells=3, target_sum=1e4, n_top_genes=2000):
    """
    Performs standard preprocessing on an AnnData object.
    """
    # 1. Quality Control
    sc.pp.filter_cells(adata, min_genes=min_genes)
    sc.pp.filter_genes(adata, min_cells=min_cells)
    
    # Calculate MT percentage
    adata.var['mt'] = adata.var_names.str.startswith('MT-')
    sc.pp.calculate_qc_metrics(adata, qc_vars=['mt'], percent_top=None, log1p=False, inplace=True)
    
    # Filter by MT percentage (typically < 5-20% depending on cell type)
    adata = adata[adata.obs.pct_counts_mt < 20, :].copy()
    
    # 2. Normalization
    sc.pp.normalize_total(adata, target_sum=target_sum)
    sc.pp.log1p(adata)
    
    # Save raw for later use
    adata.raw = adata
    
    # 3. Feature Selection (Highly Variable Genes)
    sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, subset=True)
    
    # 4. Scaling
    sc.pp.scale(adata, max_value=10)
    
    return adata

def merge_datasets(adatas, batch_key='batch'):
    """
    Merges multiple AnnData objects into one, adding a batch key.
    """
    for i, adata_item in enumerate(adatas):
        adata_item.obs[batch_key] = f"batch_{i}"
    
    import anndata as ad_module
    combined = ad_module.concat(adatas, join='inner')
    return combined
