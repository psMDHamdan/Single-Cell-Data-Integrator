from setuptools import setup, find_packages

setup(
    name="sc-integrator",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "scanpy",
        "torch",
        "click",
        "pandas",
        "numpy",
        "h5py",
        "anndata",
        "scipy",
        "matplotlib",
        "seaborn",
        "tqdm",
        "requests",
    ],
    entry_points={
        "console_scripts": [
            "sc-integrator=sc_integrator.cli:cli",
        ],
    },
)
