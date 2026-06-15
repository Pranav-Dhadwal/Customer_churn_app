# ==============================================================================
# setup.py
# ==============================================================================
# Configures local directories as an editable development package.
# Allows custom module cross-imports (e.g., 'import src') to resolve cleanly.
#
# Usage:
#   1. Activate environment:  churn_env\Scripts\activate
#   2. Install as package:     pip install -e .
# ==============================================================================

from setuptools import setup, find_packages
from typing import List

def get_requirements(file_path: str) -> List[str]:
    """
    Reads requirements.txt and filters out lines not needed by setuptools.
    """
    requirements = []
    with open(file_path) as file_obj:
        requirements = file_obj.readlines()
        # Remove newlines
        requirements = [req.replace("\n", "") for req in requirements]
        
        # Remove '-e .' if it happens to be inside your requirements file
        if "-e ." in requirements:
            requirements.remove("-e .")
            
    return requirements

setup(
    name="customer_churn_project",
    version="0.0.1",
    author="Pranav Dhadwal",
    description="A modular MLOps production pipeline for Customer Churn Prediction",
    packages=find_packages(),
    install_requires=get_requirements('requirements.txt')
)