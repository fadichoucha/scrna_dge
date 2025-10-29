import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Union

from ..dgecal.basic_methods import DGEMethods
from ..vis import plot_volcano

class DGEAnalyzer:
    """
    Main interface for differential gene expression analysis of scRNA-seq data.
    """
    
    def __init__(self, 
                 expression_df: pd.DataFrame,
                 metadata_df: pd.DataFrame,
                 group_key: str):
        """
        Initialize DGE analyzer.
        
        Parameters:
        -----------
        expression_df : DataFrame
            Expression matrix (genes × cells)
        metadata_df : DataFrame  
            Metadata (cells × features)
        group_key : str
            Column name for cell groups (e.g., cell_type)
        """
        self.expression_df = expression_df.copy()
        self.metadata_df = metadata_df.copy()
        self.group_key = group_key
        
        # Initialize methods
        self.dge_methods = DGEMethods(expression_df, metadata_df, group_key)
        
        print(f"Initialized DGE analyzer with {expression_df.shape[0]} genes and {expression_df.shape[1]} cells")
        print(f"Available groups: {self.dge_methods.groups}")
    
    def dge(self, 
            group1: Union[str, List[str]], 
            group2: Optional[Union[str, List[str]]] = None,
            methods: List[str] = ['wilcoxon'],
            min_cells: int = 10,
            evaluate_methods: bool = True,
            padj_thresh: float = 0.05,
            log2fc_thresh: float = 1.0,
            **kwargs) -> Dict[str, pd.DataFrame]:
        """
        Run DGE analysis using multiple methods and evaluate concordance.
        
        Parameters:
        -----------
        group1 : str or list
            First group(s) for comparison
        group2 : str or list, optional  
            Second group(s) for comparison
        methods : list
            Methods to run: ['wilcoxon', 't-test', 'scanpy_wilcoxon', 'scanpy_ttest', 'scanpy_logreg']
        min_cells : int
            Minimum cells per group
        evaluate_methods : bool
            Whether to evaluate method concordance
        padj_thresh : float
            P-value threshold for significance
        log2fc_thresh : float
            Log2FC threshold for significance
        **kwargs : dict
            Additional parameters
            
        Returns:
        --------
        results : dict
            Dictionary with method names as keys and results DataFrames as values
            If evaluate_methods=True, includes 'method_evaluation' key
        """
        results = {}
        
        for method in methods:
            try:
                print(f"\nRunning {method}...")
                result_df = self.dge_methods.run_dge(
                    group1=group1, 
                    group2=group2, 
                    method=method, 
                    min_cells=min_cells,
                    **kwargs
                )
                results[method] = result_df
                print(f"Found {len(result_df)} genes")
                
            except Exception as e:
                print(f"Error in {method}: {str(e)}")
                continue
        
        # Evaluate method concordance if multiple methods and requested
        if evaluate_methods and len(results) > 1:
            print("\n=== Method Evaluation ===")
            evaluation = self._evaluate_method_concordance(
                results, padj_thresh, log2fc_thresh
            )
            results['method_evaluation'] = evaluation
            
        return results
    
    def get_top_genes(self, results: pd.DataFrame, n_genes: int = 10, 
                     by: str = 'padj') -> pd.DataFrame:
        """Get top differentially expressed genes."""
        return results.nsmallest(n_genes, by)
    
    def compare_methods(self, results: Dict[str, pd.DataFrame], 
                       top_n: int = 20) -> pd.DataFrame:
        """
        Compare results across methods.
        
        Parameters:
        -----------
        results : dict
            Results from multiple methods
        top_n : int
            Number of top genes to compare
            
        Returns:
        --------
        comparison : DataFrame
            Comparison of top genes across methods
        """
        if len(results) < 2:
            raise ValueError("Need at least 2 methods for comparison")
        
        # Get top genes from each method
        top_genes = {}
        for method, df in results.items():
            if method != 'method_evaluation':  # Skip evaluation results
                top_genes[method] = set(df.nsmallest(top_n, 'padj')['gene'].values)
        
        # Create comparison
        all_genes = set()
        for genes in top_genes.values():
            all_genes.update(genes)
        
        comparison_data = []
        for gene in sorted(all_genes):
            row = {'gene': gene}
            for method in top_genes.keys():
                row[f'{method}_in_top{top_n}'] = gene in top_genes[method]
                # Get rank if available
                method_df = results[method]
                if gene in method_df['gene'].values:
                    rank = method_df[method_df['gene'] == gene].index[0] + 1
                    row[f'{method}_rank'] = rank
                else:
                    row[f'{method}_rank'] = np.nan
            comparison_data.append(row)
        
        return pd.DataFrame(comparison_data)
    
    def plot_volcano(self, results: pd.DataFrame, **kwargs):
        """
        Create volcano plot using visualization module.
        
        Parameters:
        -----------
        results : DataFrame
            DGE results
        **kwargs : dict
            Additional plotting parameters
            
        Returns:
        --------
        fig : matplotlib.figure.Figure
            The volcano plot figure
        """
        return plot_volcano(results, **kwargs)
    
    def summary_stats(self, results: pd.DataFrame, 
                     log2fc_thresh: float = 1.0, 
                     padj_thresh: float = 0.05) -> Dict[str, int]:
        """
        Generate summary statistics for DGE results.
        
        Parameters:
        -----------
        results : DataFrame
            DGE results
        log2fc_thresh : float
            Log2 fold change threshold
        padj_thresh : float
            Adjusted p-value threshold
            
        Returns:
        --------
        stats : dict
            Summary statistics
        """
        total_genes = len(results)
        significant = results['padj'] < padj_thresh
        upregulated = (results['log2FC'] > log2fc_thresh) & significant
        downregulated = (results['log2FC'] < -log2fc_thresh) & significant
        
        return {
            'total_genes': total_genes,
            'significant_genes': significant.sum(),
            'upregulated_genes': upregulated.sum(),
            'downregulated_genes': downregulated.sum(),
            'percent_significant': (significant.sum() / total_genes * 100),
        }
    
    
    def _evaluate_method_concordance(self, results: Dict[str, pd.DataFrame], 
                                   padj_thresh: float = 0.05,
                                   log2fc_thresh: float = 1.0) -> pd.DataFrame:
        """
        Evaluate concordance between different DGE methods.
        
        Parameters:
        -----------
        results : dict
            Results from multiple methods
        padj_thresh : float
            P-value threshold for significance
        log2fc_thresh : float
            Log2FC threshold for significance
            
        Returns:
        --------
        evaluation : DataFrame
            Method evaluation results
        """
        # Filter out non-method results
        method_results = {k: v for k, v in results.items() if k != 'method_evaluation'}
        methods = list(method_results.keys())
        
        # Get significant genes for each method
        sig_genes = {}
        for method, df in method_results.items():
            significant = (df['padj'] < padj_thresh) & (np.abs(df['log2FC']) > log2fc_thresh)
            sig_genes[method] = set(df[significant]['gene'].values)
        
        # Calculate pairwise overlaps
        evaluation_data = []
        
        for i, method1 in enumerate(methods):
            for j, method2 in enumerate(methods):
                if i <= j:  # Only upper triangle + diagonal
                    genes1 = sig_genes[method1]
                    genes2 = sig_genes[method2]
                    
                    if i == j:  # Same method
                        overlap = len(genes1)
                        jaccard = 1.0
                        percent_overlap = 100.0
                    else:  # Different methods
                        overlap = len(genes1 & genes2)
                        union = len(genes1 | genes2)
                        jaccard = overlap / union if union > 0 else 0.0
                        percent_overlap = overlap / min(len(genes1), len(genes2)) * 100 if min(len(genes1), len(genes2)) > 0 else 0.0
                    
                    evaluation_data.append({
                        'method1': method1,
                        'method2': method2,
                        'genes1': len(genes1),
                        'genes2': len(genes2),
                        'common_genes': overlap,
                        'jaccard_index': jaccard,
                        'percent_overlap': percent_overlap
                    })
        
        evaluation_df = pd.DataFrame(evaluation_data)
        
        # Print summary
        print(f"Significant genes per method (padj < {padj_thresh}, |log2FC| > {log2fc_thresh}):")
        for method, genes in sig_genes.items():
            print(f"  {method}: {len(genes)} genes")
        
        print(f"\nMethod concordance:")
        for _, row in evaluation_df.iterrows():
            if row['method1'] != row['method2']:
                print(f"  {row['method1']} vs {row['method2']}: {row['common_genes']} common genes "
                      f"({row['percent_overlap']:.1f}% overlap, Jaccard: {row['jaccard_index']:.3f})")
        
        return evaluation_df