"""
Single-cell RNA-seq Differential Gene Expression Analysis Package
"""

from .main.analyzer import DGEAnalyzer
from .dgecal.basic_methods import DGEMethods
from .dgecal.scanpy_methods import ScanpyMethods
from .vis import plot_volcano, plot_ma, plot_pvalue_histogram

__version__ = "0.2.0"
__all__ = [
    'DGEAnalyzer', 
    'DGEMethods',
    'ScanpyMethods',
    'plot_volcano',
    'plot_ma', 
    'plot_pvalue_histogram'
]