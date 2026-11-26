# example_score_methylcog.R
#
# Example showing how to calculate MethylCog using synthetic DNA methylation data.
#
# This script does not use real participant data.

source("R/score_methylcog.R")

# Load CpG-level scaling parameters so we can create synthetic beta values
scaling <- read.csv(
  "inst/extdata/methylcog_scaling_parameters.csv",
  stringsAsFactors = FALSE
)

# Create synthetic beta-value data for 5 example samples
set.seed(123)

synthetic_beta <- data.frame(
  sample_id = paste0("synthetic_sample_", 1:5),
  stringsAsFactors = FALSE
)

for (i in seq_len(nrow(scaling))) {
  cpg <- scaling$CpG[i]

  # Generate plausible beta values near the training mean
  values <- rnorm(
    n = 5,
    mean = scaling$training_mean[i],
    sd = 0.02
  )

  # Beta values must be between 0 and 1
  values <- pmin(pmax(values, 0), 1)

  synthetic_beta[[cpg]] <- values
}

# Calculate MethylCog
methylcog_results <- score_methylcog(
  beta_data = synthetic_beta,
  cpgs_in = "columns",
  id_col = "sample_id"
)

# View scores
print(methylcog_results$scores)

# View any missing CpGs
print(methylcog_results$missing_cpgs)
