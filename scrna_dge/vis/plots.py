"""
Visualization functions for DGE analysis results.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional


def plot_volcano(results: pd.DataFrame, 
                title: str = "Volcano Plot",
                log2fc_thresh: float = 1.0, 
                padj_thresh: float = 0.05,
                figsize: Tuple[int, int] = (8, 6)):
    """
    Create volcano plot for DGE results.
    
    Parameters:
    -----------
    results : DataFrame
        DGE results with columns: gene, log2FC, pvalue, padj
    title : str
        Plot title
    log2fc_thresh : float
        Log2 fold change threshold for significance
    padj_thresh : float
        Adjusted p-value threshold for significance
    figsize : tuple
        Figure size (width, height)
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The volcano plot figure
    """
    plt.figure(figsize=figsize)
    
    # Calculate -log10(padj)
    results = results.copy()
    results['-log10_padj'] = -np.log10(results['padj'].clip(lower=1e-300))
    
    # Color points based on significance
    significant = (np.abs(results['log2FC']) > log2fc_thresh) & (results['padj'] < padj_thresh)
    
    # Plot non-significant points
    plt.scatter(results.loc[~significant, 'log2FC'], 
               results.loc[~significant, '-log10_padj'],
               c='gray', alpha=0.5, s=20, label='Not significant')
    
    # Plot significant points
    plt.scatter(results.loc[significant, 'log2FC'],
               results.loc[significant, '-log10_padj'], 
               c='red', s=20, label='Significant')
    
    # Add threshold lines
    plt.axvline(x=log2fc_thresh, color='black', linestyle='--', alpha=0.5)
    plt.axvline(x=-log2fc_thresh, color='black', linestyle='--', alpha=0.5)
    plt.axhline(y=-np.log10(padj_thresh), color='black', linestyle='--', alpha=0.5)
    
    plt.xlabel('Log2 Fold Change')
    plt.ylabel('-Log10 Adjusted P-value')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_ma(results: pd.DataFrame,
           title: str = "MA Plot",
           padj_thresh: float = 0.05,
           figsize: Tuple[int, int] = (8, 6)):
    """
    Create MA plot (log2FC vs mean expression).
    
    Parameters:
    -----------
    results : DataFrame
        DGE results with columns: gene, log2FC, pvalue, padj, mean_expr
    title : str
        Plot title
    padj_thresh : float
        Adjusted p-value threshold for significance
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The MA plot figure
    """
    plt.figure(figsize=figsize)
    
    # Check if mean expression column exists
    if 'mean_expr' not in results.columns:
        print("Warning: 'mean_expr' column not found. Cannot create MA plot.")
        return None
    
    # Color points based on significance
    significant = results['padj'] < padj_thresh
    
    # Plot
    plt.scatter(results.loc[~significant, 'mean_expr'],
               results.loc[~significant, 'log2FC'],
               c='gray', alpha=0.5, s=20, label='Not significant')
    
    plt.scatter(results.loc[significant, 'mean_expr'],
               results.loc[significant, 'log2FC'],
               c='red', s=20, label='Significant')
    
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    plt.xlabel('Mean Expression')
    plt.ylabel('Log2 Fold Change')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_pvalue_histogram(results: pd.DataFrame,
                         figsize: Tuple[int, int] = (8, 6)):
    """
    Plot histogram of p-values to assess test quality.
    
    Parameters:
    -----------
    results : DataFrame
        DGE results with pvalue column
    figsize : tuple
        Figure size
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The histogram figure
    """
    plt.figure(figsize=figsize)
    
    plt.hist(results['pvalue'], bins=50, alpha=0.7, edgecolor='black')
    plt.xlabel('P-value')
    plt.ylabel('Frequency')
    plt.title('P-value Distribution')
    plt.axvline(x=0.05, color='red', linestyle='--', alpha=0.7, label='p=0.05')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return plt.gcf()


def plot_top_genes_heatmap(results: pd.DataFrame, 
                          expression_df: pd.DataFrame,
                          metadata_df: pd.DataFrame,
                          group_key: str,
                          n_genes: int = 20,
                          figsize: Optional[Tuple[int, int]] = None):
    """
    Plot heatmap of top differentially expressed genes.
    
    Parameters:
    -----------
    results : DataFrame
        DGE results
    expression_df : DataFrame
        Expression matrix
    metadata_df : DataFrame
        Cell metadata
    group_key : str
        Column name for grouping
    n_genes : int
        Number of top genes to plot
    figsize : tuple, optional
        Figure size
        
    Returns:
    --------
    fig : matplotlib.figure.Figure
        The heatmap figure
    """
    try:
        import seaborn as sns
    except ImportError:
        print("Warning: seaborn not available. Cannot create heatmap.")
        return None
    
    # Get top genes
    top_genes = results.nsmallest(n_genes, 'padj')['gene'].values
    
    # Get expression data for top genes
    expr_subset = expression_df.loc[top_genes]
    
    # Sort cells by group
    sorted_cells = metadata_df.sort_values(group_key).index
    expr_subset = expr_subset[sorted_cells]
    
    # Create figure
    if figsize is None:
        figsize = (12, max(6, n_genes * 0.3))
    
    plt.figure(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(expr_subset, 
                cmap='RdBu_r',
                center=0,
                cbar_kws={'label': 'Expression'},
                xticklabels=False,
                yticklabels=top_genes)
    
    plt.title(f'Top {n_genes} Differentially Expressed Genes')
    plt.xlabel('Cells')
    plt.ylabel('Genes')
    plt.tight_layout()
    
    return plt.gcf()
