"""Install script for setuptools."""

from setuptools import find_packages
from setuptools import setup

setup(
    name="flexmol",
    version="1.0.0",
    description="",
    license="The MIT License",
    packages=find_packages(
        exclude=["scripts", "tests", "example_data", "docker", "figure"]
    ),
    install_requires=[
        "numpy",
        "pandas",
        "scikit-learn-extra",
    ],
    classifiers=[
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: POSIX :: Linux",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
)
