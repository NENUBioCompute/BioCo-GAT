# example_score_methylcog.R
#
# Example showing how to calculate MethylCog using synthetic DNA methylation data.
# This script does not use real participant data.

source("R/score_methylcog.R")

# Load synthetic beta-value data
synthetic_beta <- read.csv(
  "examples/synthetic_beta_values.csv",
  stringsAsFactors = FALSE
)

# Calculate MethylCog
methylcog_results <- score_methylcog(
  beta_data = synthetic_beta,
  cpgs_in = "columns",
  id_col = "sample_id"
)

# View scores
print(methylcog_results$scores)

# Optional: compare against expected output
expected_output <- read.csv(
  "examples/expected_output.csv",
  stringsAsFactors = FALSE
)

comparison <- merge(
  methylcog_results$scores,
  expected_output,
  by = "sample_id",
  suffixes = c("_calculated", "_expected")
)

comparison$methylcog_raw_difference <-
  comparison$methylcog_raw_calculated - comparison$methylcog_raw_expected

comparison$methylcog_z_difference <-
  comparison$methylcog_z_calculated - comparison$methylcog_z_expected

print(comparison)

# Check whether calculated and expected scores match within numerical tolerance.
# Very small differences can occur because CSV files store rounded numeric values.
raw_diff <- max(abs(
  methylcog_results$scores$methylcog_raw - expected_output$methylcog_raw
))

z_diff <- max(abs(
  methylcog_results$scores$methylcog_z - expected_output$methylcog_z
))

stopifnot(raw_diff < 1e-6)
stopifnot(z_diff < 1e-6)

message("MethylCog example ran successfully.")

