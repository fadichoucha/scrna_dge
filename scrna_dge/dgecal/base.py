from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union

class BaseDGE(ABC):
    """Base class for differential gene expression algorithms.
    Support for group vs group or group vs rest comparisons.
    """
    
    def __init__(self, 
                 expression_df: pd.DataFrame,
                 metadata_df: pd.DataFrame,
                 group_key: str):
        """
        Initialize DGE algorithm.
        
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
        
        if group_key not in metadata_df.columns:
            raise ValueError(f"Group key '{group_key}' not found in metadata columns")
        
        if not expression_df.columns.equals(metadata_df.index):
            raise ValueError("Expression and metadata cells do not match exactly")
        
        # Get available groups
        self.groups = list(self.metadata_df[group_key].unique())
        self.groups = [g for g in self.groups if pd.notna(g)]  # Remove NaN values
        
        if len(self.groups) < 2:
            raise ValueError(f"Need at least 2 groups for comparison, found {len(self.groups)}")
    
    @abstractmethod
    def run_dge(self, 
               group1: Union[str, List[str]], 
               group2: Optional[Union[str, List[str]]] = None,
               **kwargs) -> pd.DataFrame:
        """
        Run differential gene expression analysis.
        
        Parameters:
        -----------
        group1 : str or list of str
            First group(s) for comparison
        group2 : str or list of str, optional
            Second group(s) for comparison. If None, compare against all other groups
        **kwargs : dict
            Additional method-specific parameters
            
        Returns:
        --------
        results_df : DataFrame
            DGE results with columns: gene, log2FC, pvalue, padj
        """
        pass
    
    def _validate_groups(self, group1: Union[str, List[str]], 
                        group2: Optional[Union[str, List[str]]] = None) -> Tuple[List[str], List[str]]:
        """
        Validate and standardize group inputs.
        
        Parameters:
        -----------
        group1 : str or list of str
            First group(s)
        group2 : str or list of str, optional
            Second group(s)
            
        Returns:
        --------
        group1_list : list of str
            Validated first group(s)
        group2_list : list of str
            Validated second group(s)
        """
        if isinstance(group1, str):
            group1_list = [group1]
        else:
            group1_list = list(group1)
            
        for g in group1_list:
            if g not in self.groups:
                raise ValueError(f"Group '{g}' not found in available groups: {self.groups}")
        
        if group2 is None:
            # Compare against all other groups
            group2_list = [g for g in self.groups if g not in group1_list]
        else:
            if isinstance(group2, str):
                group2_list = [group2]
            else:
                group2_list = list(group2)
                
            # Validate group2
            for g in group2_list:
                if g not in self.groups:
                    raise ValueError(f"Group '{g}' not found in available groups: {self.groups}")
        
        if len(group2_list) == 0:
            raise ValueError("No groups available for comparison")
            
        # Check for overlap
        overlap = set(group1_list) & set(group2_list)
        if overlap:
            raise ValueError(f"Groups overlap between comparisons: {overlap}")
        
        return group1_list, group2_list
    
    def _get_group_cells(self, groups: List[str]) -> List[str]:
        """
        Get cell IDs for specified groups.
        
        Parameters:
        -----------
        groups : list of str
            Group names
            
        Returns:
        --------
        cell_ids : list of str
            Cell IDs belonging to the groups
        """
        mask = self.metadata_df[self.group_key].isin(groups)
        return list(self.metadata_df[mask].index)
    
    def _format_results(self, results: Dict[str, Union[float, List[float]]], 
                       gene_names: List[str]) -> pd.DataFrame:
        """
        Format DGE results into standard DataFrame.
        
        Parameters:
        -----------
        results : dict
            Dictionary with keys: log2FC, pvalue, padj
        gene_names : list of str
            Gene names
            
        Returns:
        --------
        results_df : DataFrame
            Formatted results
        """
        results_df = pd.DataFrame({
            'gene': gene_names,
            'log2FC': results['log2FC'],
            'pvalue': results['pvalue'],
            'padj': results.get('padj', results['pvalue'])  # Use pvalue if padj not available
        })
        
        # Sort by p-value
        results_df = results_df.sort_values('pvalue').reset_index(drop=True)
        
        return results_df
