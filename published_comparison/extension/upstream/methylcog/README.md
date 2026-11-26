# MethylCog

This repository contains code and scoring files for **MethylCog**, a blood DNA methylation (DNAm) proxy for general cognitive ability.

MethylCog was developed using elastic net regression to predict a principal component-derived measure of general cognitive ability from blood DNAm CpG sites. The final score includes 29 CpGs.

## Citation

O'Shea DM, Wang L, Lukacsovich D, Dhanekula D, Zhang W, Galvin C, Joshi M, Besser L, Rundek T, Galvin JE.  
Development and validation of MethylCog, a blood DNA methylation proxy for cognition.  
*Alzheimer's & Dementia*. 2026;22:e71421.  
https://doi.org/10.1002/alz.71421


## Software archive

The MethylCog scoring code and repository materials are archived on Zenodo.

Version v1.0.1 DOI: 10.5281/zenodo.20430921


## Repository contents

This repository will include:

- R code for calculating MethylCog from DNA methylation beta values
- The published 29-CpG MethylCog weights
- Training-set scaling parameters needed to compute the score
- Example code using synthetic data
- Documentation for reproducing the analytic workflow

## Data availability

Individual-level participant data are not included in this repository.

The original analyses used data from the Health and Retirement Study-Harmonized Cognitive Assessment Protocol (HRS-HCAP) and the Healthy Brain Initiative (HBI). These datasets include restricted and/or participant-level genetic, epigenetic, cognitive, biomarker, neuroimaging, and clinical variables and cannot be shared publicly through GitHub.

Users should obtain appropriate data access approvals from the relevant data repositories or study teams.

## Intended use

This repository is intended to support reproducibility and allow other researchers to calculate MethylCog in independent DNA methylation datasets when they have appropriate access to DNAm beta values.

## How to calculate MethylCog

To calculate MethylCog in a new DNA methylation dataset, the input data should contain beta values for the 29 CpGs included in the MethylCog score.

The scoring function expects either:

- rows = samples and columns = CpGs, or
- rows = CpGs and columns = samples

The main scoring files are:

- `R/score_methylcog.R`
- `inst/extdata/methylcog_29cpg_weights.csv`
- `inst/extdata/methylcog_scaling_parameters.csv`
- `inst/extdata/methylcog_score_scalers.csv`

Example usage:

```r
source("R/score_methylcog.R")

beta_data <- read.csv("your_beta_values.csv", stringsAsFactors = FALSE)

methylcog_results <- score_methylcog(
  beta_data = beta_data,
  cpgs_in = "columns",
  id_col = "sample_id"
)

methylcog_results$scores
```

The output includes:

- `methylcog_raw`: raw weighted MethylCog score
- `methylcog_z`: MethylCog score standardized to the training-set distribution
- `n_cpgs_expected`: number of CpGs expected
- `n_cpgs_available`: number of CpGs available in the input data
- `n_cpgs_missing`: number of missing CpGs
- `percent_cpgs_missing`: percent of expected CpGs missing
## Contact

Deirdre M. O'Shea, PhD  
Comprehensive Center for Brain Health  
Department of Neurology  
University of Miami Miller School of Medicine  
Email: dxo334@miami.edu
