import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union, Tuple
from scipy import stats
import warnings

from .base import BaseDGE
from .scanpy_methods import ScanpyMethods

class DGEMethods(BaseDGE):
    """Differential expression methods for single-cell RNA-seq data.
    Implements Wilcoxon rank-sum test and t-test for scRNA-seq data.
    """
    
    def __init__(self, 
                 expression_df: pd.DataFrame,
                 metadata_df: pd.DataFrame,
                 group_key: str):
        """
        Parameters:
        -----------
        expression_df : DataFrame
            Expression matrix (genes × cells). Can be raw counts or log-normalized data.
        metadata_df : DataFrame
            Metadata (cells × features)
        group_key : str
            Column name for cell groups (e.g., cell_type)
        """
        super().__init__(expression_df, metadata_df, group_key)
        # Initialize scanpy methods for comparison
        self._scanpy_methods = ScanpyMethods(expression_df, metadata_df, group_key)
        
        self._is_log_normalized = self._check_if_log_normalized()
    
    def _check_if_log_normalized(self) -> bool:
        """
        Check if the expression data is already log-normalized.
        
        Returns:
        --------
        bool : True if data appears to be log-normalized
        """
        sample = self.expression_df.iloc[:min(100, len(self.expression_df)), 
                                         :min(100, self.expression_df.shape[1])]
        
        # If data contains decimals, it's likely log-normalized
        has_decimals = not np.allclose(sample.values, 
                                       np.round(sample.values), 
                                       atol=1e-10)
        
        # If max value is small (e.g., < 20), likely log-normalized
        max_val = sample.values.max()
        
        return has_decimals or max_val < 20
    
    def run_dge(self, 
               group1: Union[str, List[str]], 
               group2: Optional[Union[str, List[str]]] = None,
               method: str = "wilcoxon",
               min_cells: int = 10,
               filter_genes: bool = True,
               min_cells_per_gene: int = 3,
               min_counts: float = 0,
               min_in_group_fraction: float = 0.1,
               **kwargs) -> pd.DataFrame:
        """
        Run differential gene expression analysis optimized for scRNA-seq.
        
        Parameters:
        -----------
        group1 : str or list of str
            First group(s) for comparison
        group2 : str or list of str, optional
            Second group(s) for comparison. If None, compare against all other groups
        method : str
            Statistical method ('wilcoxon', 't-test', 'scanpy_wilcoxon', 'scanpy_ttest', 'scanpy_logreg')
        min_cells : int
            Minimum cells per group for analysis
        filter_genes : bool
            Whether to filter lowly expressed genes before testing
        min_cells_per_gene : int
            Minimum number of cells expressing a gene (for filtering)
        min_counts : float
            Minimum expression level to consider a gene expressed
        min_in_group_fraction : float
            Minimum fraction of cells in a group that should express a gene
        **kwargs : dict
            Additional method-specific parameters
            
        Returns:
        --------
        results_df : DataFrame
            DGE results with columns: gene, log2FC, pvalue, padj, pct_in_group1, pct_in_group2,
            mean_expr_group1, mean_expr_group2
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
        if self._is_log_normalized:
            print("Data appears to be log-normalized")
        else:
            print("Data appears to be raw counts")
        
        # Get expression data for comparison
        expr1 = self.expression_df[group1_cells]
        expr2 = self.expression_df[group2_cells]
        
        # Filter lowly expressed genes
        if filter_genes:
            expr1, expr2 = self._filter_genes(expr1, expr2, min_cells_per_gene, min_counts)
            print(f"Testing {len(expr1)} genes after filtering")
        
        # Run specified method
        if method in ["scanpy_wilcoxon", "scanpy_ttest", "scanpy_logreg"]:
            return self._scanpy_methods.run_dge(group1, group2, method, min_cells, **kwargs)
        elif method == "wilcoxon":
            results = self._run_wilcoxon(expr1, expr2, 
                                        min_in_group_fraction=min_in_group_fraction, 
                                        **kwargs)
        elif method == "t-test":
            results = self._run_ttest(expr1, expr2, **kwargs)
        else:
            raise ValueError(f"Unknown method: {method}. Choose from 'wilcoxon', 't-test', "
                           f"'scanpy_wilcoxon', 'scanpy_ttest', 'scanpy_logreg'")
        
        results_df = self._format_results(results, expr1.index.tolist())
        
        # Add percentage of cells expressing each gene and mean expression
        results_df = self._add_expression_statistics(results_df, expr1, expr2)
        
        return results_df
    
    def _filter_genes(self, expr1: pd.DataFrame, expr2: pd.DataFrame, 
                     min_cells: int = 3, min_counts: float = 0) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Filter genes based on expression criteria.
        
        Parameters:
        -----------
        expr1 : DataFrame
            Expression data for group 1
        expr2 : DataFrame
            Expression data for group 2
        min_cells : int
            Minimum number of cells expressing a gene
        min_counts : float
            Minimum expression level to consider a gene expressed
            
        Returns:
        --------
        Filtered expression dataframes for both groups
        """
        n_cells1 = (expr1 > min_counts).sum(axis=1)
        n_cells2 = (expr2 > min_counts).sum(axis=1)
        keep = (n_cells1 >= min_cells) | (n_cells2 >= min_cells)
        
        return expr1[keep], expr2[keep]
    
    def _calculate_log2fc(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate log2 fold change.
        Similar to the scanpy method.
        
        Parameters:
        -----------
        x : array
            Expression values for group 1
        y : array
            Expression values for group 2
            
        Returns:
        --------
        log2 fold change
        """
        if self._is_log_normalized:
            # Data is already log-normalized (log1p transformed)
            mean1 = np.mean(x)
            mean2 = np.mean(y)
            # Convert from natural log to log2
            log2fc = (mean1 - mean2) / np.log(2)
        else:
            # Raw counts: apply log1p transformation
            mean1 = np.mean(np.log1p(x))
            mean2 = np.mean(np.log1p(y))
            log2fc = (mean1 - mean2) / np.log(2)
        
        return log2fc
    
    def _run_wilcoxon(self, expr1: pd.DataFrame, expr2: pd.DataFrame,
                     min_in_group_fraction: float = 0.1,
                     handle_zeros: bool = True,
                     **kwargs) -> Dict[str, List[float]]:
        """
        Run Wilcoxon rank-sum test optimized for zero-inflated scRNA-seq data.
        
        Parameters:
        -----------
        expr1 : DataFrame
            Expression data for group 1
        expr2 : DataFrame
            Expression data for group 2
        min_in_group_fraction : float
            Minimum fraction of cells expressing a gene to compute meaningful statistics
        handle_zeros : bool
            Whether to handle zero-inflation specially
            
        Returns:
        --------
        results : dict
            Dictionary with log2FC, pvalue, and padj
        """
        genes = expr1.index
        log2fc = []
        pvalues = []
        
        for gene in genes:
            x = expr1.loc[gene].values
            y = expr2.loc[gene].values

            # Calculate log2 fold change
            log2fc_val = self._calculate_log2fc(x, y)
            log2fc.append(log2fc_val)
            
            # Check expression fraction
            n_expr1 = np.sum(x > 0)
            n_expr2 = np.sum(y > 0)
            
            frac_expr1 = n_expr1 / len(x)
            frac_expr2 = n_expr2 / len(y)
            
            # If gene is barely expressed, set p-value to 1
            if frac_expr1 < min_in_group_fraction and frac_expr2 < min_in_group_fraction:
                pvalues.append(1.0)
                continue
            
            # Handle zero-inflation if requested
            if handle_zeros:
                zero_frac = (np.sum(x == 0) + np.sum(y == 0)) / (len(x) + len(y))
                
                if zero_frac > 0.9:  # Very high zero inflation
                    # Compare only non-zero values
                    x_nonzero = x[x > 0]
                    y_nonzero = y[y > 0]
                    
                    if len(x_nonzero) >= 3 and len(y_nonzero) >= 3:
                        try:
                            _, pval = stats.mannwhitneyu(x_nonzero, y_nonzero, 
                                                        alternative='two-sided')
                        except Exception:
                            pval = 1.0
                    else:
                        # Not enough non-zero values for meaningful comparison
                        pval = 1.0
                else:
                    # Standard test for moderate to low zero inflation
                    try:
                        # Check if distributions are identical
                        if np.array_equal(x, y):
                            pval = 1.0
                        else:
                            _, pval = stats.mannwhitneyu(x, y, alternative='two-sided')
                    except Exception:
                        pval = 1.0
            else:
                try:
                    if np.array_equal(x, y):
                        pval = 1.0
                    else:
                        _, pval = stats.mannwhitneyu(x, y, alternative='two-sided')
                except Exception:
                    pval = 1.0
            
            pvalues.append(pval)
        
        # Multiple testing correction
        padj = self._benjamini_hochberg_correction(pvalues)
        
        return {
            'log2FC': log2fc,
            'pvalue': pvalues,
            'padj': padj
        }
    
    def _run_ttest(self, expr1: pd.DataFrame, expr2: pd.DataFrame,
                  **kwargs) -> Dict[str, List[float]]:
        """
        Run Welch's t-test for differential expression.
        
        Parameters:
        -----------
        expr1 : DataFrame
            Expression data for group 1
        expr2 : DataFrame
            Expression data for group 2
            
        Returns:
        --------
        results : dict
            Dictionary with log2FC, pvalue, and padj
        """
        genes = expr1.index
        log2fc = []
        pvalues = []
        
        for gene in genes:
            x = expr1.loc[gene].values
            y = expr2.loc[gene].values

            # Calculate log2 fold change
            log2fc_val = self._calculate_log2fc(x, y)
            log2fc.append(log2fc_val)
            
            # Perform Welch's t-test (unequal variances)
            try:
                # Check for zero variance case
                if np.var(x) == 0 and np.var(y) == 0:
                    if np.mean(x) == np.mean(y):
                        pval = 1.0
                    else:
                        pval = 0.0  # Significantly different constants
                else:
                    _, pval = stats.ttest_ind(x, y, equal_var=False, nan_policy='raise')
                    
                    # Handle edge cases
                    if np.isnan(pval):
                        pval = 1.0
                        
            except Exception:
                pval = 1.0
            
            pvalues.append(pval)
        
        # Multiple testing correction
        padj = self._benjamini_hochberg_correction(pvalues)
        
        return {
            'log2FC': log2fc,
            'pvalue': pvalues,
            'padj': padj
        }
    
    def _benjamini_hochberg_correction(self, pvalues: List[float]) -> List[float]:
        """
        Apply Benjamini-Hochberg FDR correction.
        
        Parameters:
        -----------
        pvalues : list
            List of p-values
            
        Returns:
        --------
        Adjusted p-values
        """
        try:
            from statsmodels.stats.multitest import multipletests
            # Handle NaN and invalid values
            pvalues = np.array(pvalues)
            
            nan_mask = np.isnan(pvalues)
            inf_mask = np.isinf(pvalues)
            invalid_mask = nan_mask | inf_mask
            
            pvalues[invalid_mask] = 1.0
            
            # Apply correction
            if np.sum(~invalid_mask) > 0:
                _, padj, _, _ = multipletests(pvalues, method='fdr_bh')
            else:
                padj = np.ones_like(pvalues)
            
            # Restore invalid values
            padj[invalid_mask] = np.nan
            
            # Ensure values are between 0 and 1
            padj = np.clip(padj, 0, 1)
            
            return padj.tolist()
            
        except ImportError:
            # raise error if statsmodels is not available
            raise ImportError("statsmodels is required for Benjamini-Hochberg correction. " \
            "Please install it via 'pip install statsmodels'")
    
    def _add_expression_statistics(self, results_df: pd.DataFrame, 
                                  expr1: pd.DataFrame, 
                                  expr2: pd.DataFrame) -> pd.DataFrame:
        """
        Add some expression statistics to results.
        
        Parameters:
        -----------
        results_df : DataFrame
            Results dataframe
        expr1 : DataFrame
            Expression data for group 1
        expr2 : DataFrame
            Expression data for group 2
            
        Returns:
        --------
        Updated results dataframe with expression statistics
        """
        pct1 = []
        pct2 = []
        mean_expr1_all = []
        mean_expr2_all = []
        mean_expr1_expressed = []
        mean_expr2_expressed = []
        
        for gene in results_df['gene']:
            if gene in expr1.index:
                expr1_vals = expr1.loc[gene].values
                expr2_vals = expr2.loc[gene].values
                
                # Calculate percentage of cells expressing
                pct1.append(100 * np.mean(expr1_vals > 0))
                pct2.append(100 * np.mean(expr2_vals > 0))
                
                # Mean expression across all cells
                mean_expr1_all.append(np.mean(expr1_vals))
                mean_expr2_all.append(np.mean(expr2_vals))
                
                # Mean expression in expressing cells only
                expr1_positive = expr1_vals[expr1_vals > 0]
                expr2_positive = expr2_vals[expr2_vals > 0]
                
                mean_expr1_expressed.append(
                    np.mean(expr1_positive) if len(expr1_positive) > 0 else 0
                )
                mean_expr2_expressed.append(
                    np.mean(expr2_positive) if len(expr2_positive) > 0 else 0
                )
            else:
                # Gene not found (shouldn't happen)
                pct1.append(0)
                pct2.append(0)
                mean_expr1_all.append(0)
                mean_expr2_all.append(0)
                mean_expr1_expressed.append(0)
                mean_expr2_expressed.append(0)
        
        # Add all statistics to results
        results_df['pct_in_group1'] = pct1
        results_df['pct_in_group2'] = pct2
        results_df['mean_expr_group1'] = mean_expr1_all
        results_df['mean_expr_group2'] = mean_expr2_all
        results_df['mean_expr_in_expressing_group1'] = mean_expr1_expressed
        results_df['mean_expr_in_expressing_group2'] = mean_expr2_expressed
        
        return results_df
    
    def summary_statistics(self, expr1: pd.DataFrame, 
                          expr2: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate summary statistics for quality control.
        
        Parameters:
        -----------
        expr1 : DataFrame
            Expression data for group 1
        expr2 : DataFrame
            Expression data for group 2
            
        Returns:
        --------
        DataFrame with summary statistics per gene
        """
        stats_dict = {
            'gene': expr1.index.tolist(),
            'mean_group1': expr1.mean(axis=1).values,
            'mean_group2': expr2.mean(axis=1).values,
            'std_group1': expr1.std(axis=1).values,
            'std_group2': expr2.std(axis=1).values,
            'n_zeros_group1': (expr1 == 0).sum(axis=1).values,
            'n_zeros_group2': (expr2 == 0).sum(axis=1).values,
            'zero_fraction_total': ((expr1 == 0).sum(axis=1) + (expr2 == 0).sum(axis=1)).values / 
                                  (expr1.shape[1] + expr2.shape[1])
        }
        
        return pd.DataFrame(stats_dict)