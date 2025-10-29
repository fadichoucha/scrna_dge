"""
Scanpy-based DGE methods using actual scanpy library functions.
These use the real scanpy implementation for accurate comparison.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union
import warnings

from .base import BaseDGE

try:
    import scanpy as sc
    import anndata as ad
    SCANPY_AVAILABLE = True
except ImportError:
    SCANPY_AVAILABLE = False
    warnings.warn("Scanpy not available. Install with: pip install scanpy")


class ScanpyMethods(BaseDGE):
    """
    Scanpy-based differential expression methods.
    """
    
    def __init__(self, 
                 expression_df: pd.DataFrame,
                 metadata_df: pd.DataFrame,
                 group_key: str):
        """
        Initialize Scanpy methods wrapper.
        
        Parameters:
        -----------
        expression_df : DataFrame
            Expression matrix (genes × cells)
        metadata_df : DataFrame
            Metadata (cells × features)
        group_key : str
            Column name for cell groups (e.g., cell_type)
        """
        super().__init__(expression_df, metadata_df, group_key)
        
        if not SCANPY_AVAILABLE:
            raise ImportError("Scanpy is required for ScanpyMethods. Install with: pip install scanpy")
        
        # Create AnnData object for scanpy
        self.adata = self._create_anndata()
    
    def _create_anndata(self) -> 'ad.AnnData':
        """
        Create AnnData object from expression and metadata.
        
        Returns:
        --------
        adata : AnnData
            AnnData object for scanpy
        """
        # Create AnnData object (cells × genes, so we need to transpose)
        adata = ad.AnnData(X=self.expression_df.T.values, dtype=np.float32)
        
        # Add gene names
        adata.var_names = self.expression_df.index
        adata.var_names_make_unique()
        
        # Add cell names
        adata.obs_names = self.expression_df.columns
        adata.obs_names_make_unique()
        
        # Add metadata
        for col in self.metadata_df.columns:
            adata.obs[col] = self.metadata_df[col].values
        
        return adata
    
    def run_dge(self, 
               group1: Union[str, List[str]], 
               group2: Optional[Union[str, List[str]]] = None,
               method: str = "scanpy_wilcoxon",
               min_cells: int = 10,
               **kwargs) -> pd.DataFrame:
        """
        Run differential gene expression using actual scanpy functions.
        
        Parameters:
        -----------
        group1 : str or list of str
            First group(s) for comparison
        group2 : str or list of str, optional
            Second group(s) for comparison. If None, compare against all other groups
        method : str
            Statistical method ('scanpy_wilcoxon', 'scanpy_ttest', 'scanpy_logreg')
        min_cells : int
            Minimum cells per group for analysis
        **kwargs : dict
            Additional method-specific parameters
            
        Returns:
        --------
        results_df : DataFrame
            DGE results with columns: gene, log2FC, pvalue, padj
        """
        group1_list, group2_list = self._validate_groups(group1, group2)
        
        # Get cells for each group
        group1_cells = self._get_group_cells(group1_list)
        group2_cells = self._get_group_cells(group2_list)
        
        # Check minimum cell requirements
        if len(group1_cells) < min_cells:
            raise ValueError(f"Group1 has {len(group1_cells)} cells, minimum required: {min_cells}")
        if len(group2_cells) < min_cells:
            raise ValueError(f"Group2 has {len(group2_cells)} cells, minimum required: {min_cells}")
        
        print(f"Running {method} on {len(group1_cells)} vs {len(group2_cells)} cells")
        
        # Prepare scanpy method name
        scanpy_method = method.replace('scanpy_', '')  # Remove 'scanpy_' prefix
        if scanpy_method == 'logreg':
            scanpy_method = 'logreg'
        elif scanpy_method == 'ttest':
            scanpy_method = 't-test_overestim_var'  # Scanpy's default t-test
        elif scanpy_method == 'wilcoxon':
            scanpy_method = 'wilcoxon'
        
        # Create temporary group column for scanpy
        temp_group_col = f'_temp_comparison_{hash(str(group1_list + group2_list)) % 10000}'
        
        # Mark cells for comparison
        self.adata.obs[temp_group_col] = 'other'
        group1_mask = self.adata.obs_names.isin(group1_cells)
        group2_mask = self.adata.obs_names.isin(group2_cells)
        
        self.adata.obs.loc[group1_mask, temp_group_col] = 'group1'
        self.adata.obs.loc[group2_mask, temp_group_col] = 'group2'
        
        # Filter to only cells in the comparison
        comparison_mask = self.adata.obs[temp_group_col].isin(['group1', 'group2'])
        adata_subset = self.adata[comparison_mask].copy()
        
        try:
            # Run scanpy differential expression
            sc.tl.rank_genes_groups(
                adata_subset, 
                groupby=temp_group_col, 
                groups=['group1'],  # Compare group1 vs group2
                reference='group2',
                method=scanpy_method,
                **kwargs
            )
            
            # Extract results
            results_df = self._extract_scanpy_results(adata_subset, 'group1')
            
        finally:
            # Clean up temporary column
            if temp_group_col in self.adata.obs.columns:
                del self.adata.obs[temp_group_col]
        
        return results_df
    
    def _extract_scanpy_results(self, adata: 'ad.AnnData', group_name: str) -> pd.DataFrame:
        """
        Extract results from scanpy rank_genes_groups output.
        
        Parameters:
        -----------
        adata : AnnData
            AnnData object with rank_genes_groups results
        group_name : str
            Name of the group to extract results for
            
        Returns:
        --------
        results_df : DataFrame
            Formatted DGE results
        """
        if 'rank_genes_groups' not in adata.uns:
            raise ValueError("No rank_genes_groups results found in adata.uns")
        
        result = adata.uns['rank_genes_groups']
        
        # Extract data for the specified group
        genes = result['names'][group_name] if hasattr(result['names'][group_name], '__len__') else [result['names'][group_name]]
        pvalues = result['pvals'][group_name] if hasattr(result['pvals'][group_name], '__len__') else [result['pvals'][group_name]]
        padj = result['pvals_adj'][group_name] if hasattr(result['pvals_adj'][group_name], '__len__') else [result['pvals_adj'][group_name]]
        log2fc = result['logfoldchanges'][group_name] if hasattr(result['logfoldchanges'][group_name], '__len__') else [result['logfoldchanges'][group_name]]
        
        # Convert to lists if they're numpy arrays
        genes = list(genes) if hasattr(genes, '__iter__') else [genes]
        pvalues = list(pvalues) if hasattr(pvalues, '__iter__') else [pvalues]
        padj = list(padj) if hasattr(padj, '__iter__') else [padj]
        log2fc = list(log2fc) if hasattr(log2fc, '__iter__') else [log2fc]
        
        # Create results DataFrame
        results_df = pd.DataFrame({
            'gene': genes,
            'log2FC': log2fc,
            'pvalue': pvalues,
            'padj': padj
        })
        
        # Remove any NaN gene names and sort by p-value
        results_df = results_df.dropna(subset=['gene'])
        results_df = results_df.sort_values('pvalue').reset_index(drop=True)
        
        return results_df
