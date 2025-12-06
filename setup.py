from setuptools import setup, find_packages

setup(
    name='eda_package',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'streamlit',
        'matplotlib',
        'seaborn',
    ],
)