import click
import os
import scanpy as sc
import torch
from .data import download_geo_dataset, load_dataset
from .processing import preprocess_adata, merge_datasets
from .models import VAE, train_vae, get_latent_representation
from .utils import plot_umap, run_clustering

@click.group()
def cli():
    """Single-Cell Data Integrator: Integrate scRNA-seq datasets with ease."""
    pass

@cli.command()
@click.argument('gse_id')
@click.option('--output-dir', default='data', help='Directory to save downloaded data.')
def intake(gse_id, output_dir):
    """Download a dataset from GEO."""
    path = download_geo_dataset(gse_id, output_dir)
    if path:
        click.echo(f"Successfully downloaded {gse_id} to {path}")
    else:
        click.echo(f"Failed to download {gse_id}")

@cli.command()
@click.argument('paths', nargs=-1)
@click.option('--output', default='integrated_adata.h5ad', help='Path to save integrated AnnData.')
@click.option('--epochs', default=50, help='Number of training epochs.')
def integrate(paths, output, epochs):
    """Preprocess and integrate multiple datasets."""
    if not paths:
        click.echo("Please provide at least one dataset path or GSE ID.")
        return

    adatas = []
    for path in paths:
        click.echo(f"Loading {path}...")
        # Check if path is a GSE ID or a file
        if path.startswith("GSE") and not os.path.exists(path):
            actual_path = os.path.join("data", path)
            if not os.path.exists(actual_path):
                click.echo(f"Downloading {path} first...")
                actual_path = download_geo_dataset(path)
        else:
            actual_path = path

        adata = load_dataset(actual_path)
        click.echo(f"Preprocessing {path}...")
        adata = preprocess_adata(adata)
        adatas.append(adata)

    click.echo("Merging datasets...")
    combined = merge_datasets(adatas)
    
    click.echo("Training VAE for integration...")
    input_dim = combined.shape[1]
    model = VAE(input_dim)
    
    # Extract data for training (HVGs usually)
    data_train = combined.X.toarray() if hasattr(combined.X, "toarray") else combined.X
    model = train_vae(model, data_train, epochs=epochs)
    
    click.echo("Extracting latent representation...")
    latent = get_latent_representation(model, data_train)
    combined.obsm['X_latent'] = latent
    
    click.echo(f"Saving integrated dataset to {output}...")
    combined.write(output)
    click.echo("Done!")

@cli.command()
@click.argument('adata_path')
@click.option('--color', default='batch', help='Obs column to color by.')
@click.option('--output-plot', default='umap_plot.png', help='Path to save UMAP plot.')
def plot(adata_path, color, output_plot):
    """Generate UMAP visualization for integrated data."""
    click.echo(f"Loading {adata_path}...")
    adata = sc.read_h5ad(adata_path)
    
    click.echo("Generating UMAP...")
    plot_umap(adata, color=[color], title=f"Integrated scRNA-seq ({color})", save_path=output_plot)
    click.echo(f"Plot saved to {output_plot}")

if __name__ == '__main__':
    cli()
