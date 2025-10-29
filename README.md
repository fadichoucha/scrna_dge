# scRNA-seq Differential Gene Expression Analysis Package

A simple, modular Python package for differential gene expression analysis of single-cell RNA-seq data using pandas DataFrames.

## Features

- **Multiple statistical methods**: Wilcoxon rank-sum test, t-test, t-test with overestimated variance
- **Real scanpy integration**: Uses actual `scanpy.tl.rank_genes_groups()` functions for comparison
- **Method concordance evaluation**: Automatic comparison with Jaccard indices and overlap metrics
- **Group comparisons**: Group vs group, group vs rest
- **Visualization**: Volcano plots, MA plots, p-value histograms
- **Modular design**: Separate modules for calculations, utilities, and visualizations
- **Simple interface**: Easy-to-use API similar to scanpy

## Package Structure

```
scrna_dge/
├── main/           # Main analyzer interface
│   └── analyzer.py
├── dgecal/         # DGE calculation methods
│   ├── base.py
│   └── basic_methods.py
├── utils/          # Utility functions
│   └── data_utils.py
└── vis/            # Visualization functions
    └── plots.py
```

## Installation

```bash
# Clone or download the package
# Navigate to the package directory
# Add to your Python path or install in development mode
pip install -e .
```

## Quick Start

```python
from scrna_dge import DGEAnalyzer, create_sample_data, plot_volcano

# 1. Create sample data (or load your own)
expression_df, metadata_df = create_sample_data(
    n_genes=1000, 
    n_cells=500, 
    n_groups=3
)

# 2. Initialize analyzer
analyzer = DGEAnalyzer(expression_df, metadata_df, group_key='cell_type')

# 3. Run analysis
results = analyzer.run_comparison(
    group1='Group_0',
    group2='Group_1',
    methods=['wilcoxon', 't-test']
)

# 4. Get summary statistics
stats = analyzer.summary_stats(results['wilcoxon'])
print(f"Significant genes: {stats['significant_genes']}")

# 5. Visualize results
fig = plot_volcano(results['wilcoxon'], title="Group_0 vs Group_1")
```

## Usage Examples

### Basic Group Comparison

```python
# Compare two specific groups
results = analyzer.run_comparison(
    group1='CellType_A',
    group2='CellType_B',
    methods=['wilcoxon']
)
```

### Group vs Rest Comparison

```python
# Compare one group against all others
results = analyzer.run_comparison(
    group1='CellType_A',
    group2=None,  # vs all other groups
    methods=['wilcoxon']
)
```

### Multiple Methods

```python
# Compare your basic methods with real scanpy
results = analyzer.run_comparison(
    group1='CellType_A',
    group2='CellType_B',
    methods=['wilcoxon', 'scanpy_wilcoxon', 't-test', 'scanpy_ttest'],
    evaluate_methods=True  # Automatic concordance analysis
)

# View method agreement
print(results['method_evaluation'])
```

### Visualization

```python
from scrna_dge.vis import plot_volcano, plot_pvalue_histogram

# Volcano plot
fig1 = plot_volcano(results['wilcoxon'], 
                    title="Differential Expression",
                    log2fc_thresh=1.0, 
                    padj_thresh=0.05)

# P-value histogram
fig2 = plot_pvalue_histogram(results['wilcoxon'])
```

## Input Data Format

- **Expression DataFrame**: Genes × Cells matrix with gene names as index and cell IDs as columns
- **Metadata DataFrame**: Cells × Features matrix with cell IDs as index
- **Group column**: Column in metadata specifying cell groups/types

## Output Format

Results are returned as pandas DataFrames with columns:
- `gene`: Gene name
- `log2FC`: Log2 fold change
- `pvalue`: P-value 
- `padj`: Adjusted p-value (Benjamini-Hochberg FDR correction)

## Statistical Methods

1. **Wilcoxon rank-sum test**: Non-parametric test for comparing distributions
2. **t-test**: Standard two-sample t-test
3. **t-test with overestimated variance**: T-test with additional variance term (scanpy-style)

## Dependencies

- pandas
- numpy
- scipy
- matplotlib
- statsmodels (optional, for multiple testing correction)
- seaborn (optional, for heatmaps)

## Testing

```bash
# Run the test script
python test_package.py

# Run the example
python example_usage.py
```

## License

This package is for research and educational purposes.
