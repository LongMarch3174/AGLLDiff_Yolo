from setuptools import setup

setup(
    name="guided-diffusion",
    license="LicenseRef-MITNC-1.0",
    license_files=["LICENSE"],
    py_modules=["guided_diffusion"],
    install_requires=["blobfile>=1.0.5", "torch", "tqdm"],
)
