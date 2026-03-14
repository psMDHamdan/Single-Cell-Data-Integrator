import os
import requests
import tarfile
import gzip
import shutil
import pandas as pd
import scanpy as sc
import anndata as ad

def download_geo_dataset(gse_id, output_dir="data"):
    """
    Downloads a GEO dataset (supplementary files) given a GSE ID.
    Note: This is a simplified downloader for demonstration.
    Real GEO downloads often require handling different sub-formats.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # GEO supplementary files URL pattern
    # Example: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE115nnn/GSE115189/suppl/GSE115189_RAW.tar
    short_id = gse_id[:5] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{short_id}/{gse_id}/suppl/{gse_id}_RAW.tar"
    
    target_path = os.path.join(output_dir, f"{gse_id}_RAW.tar")
    print(f"Downloading {gse_id} from {url}...")
    
    response = requests.get(url, stream=True)
    if response.status_code == 200:
        with open(target_path, 'wb') as f:
            for chunk in response.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"Downloaded to {target_path}")
        
        # Extract the tar file
        extract_dir = os.path.join(output_dir, gse_id)
        if not os.path.exists(extract_dir):
            os.makedirs(extract_dir)
        
        with tarfile.open(target_path) as tar:
            tar.extractall(path=extract_dir)
        print(f"Extracted to {extract_dir}")
        return extract_dir
    else:
        print(f"Failed to download {gse_id}. Status code: {response.status_code}")
        return None

def load_dataset(data_path):
    """
    Loads data into an AnnData object.
    Supports .h5ad, and common directory structures for MTX.
    """
    if data_path.endswith(".h5ad"):
        return sc.read_h5ad(data_path)
    
    # Check if it's a directory (might be MTX)
    if os.path.isdir(data_path):
        # Look for barcodes, genes/features, and matrix files
        return sc.read_10x_mtx(data_path, var_names='gene_symbols', cache=True)
    
    raise ValueError(f"Unsupported data format or path: {data_path}")

if __name__ == "__main__":
    # Example usage
    # download_geo_dataset("GSE115189")
    pass
