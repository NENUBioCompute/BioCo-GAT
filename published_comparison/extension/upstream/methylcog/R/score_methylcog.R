# score_methylcog.R
#
# Function to calculate MethylCog from DNA methylation beta values.
#
# Required files:
# - inst/extdata/methylcog_29cpg_weights.csv
# - inst/extdata/methylcog_scaling_parameters.csv
# - inst/extdata/methylcog_score_scalers.csv
#
# beta_data can be arranged either as:
# - rows = samples, columns = CpGs
# - rows = CpGs, columns = samples

score_methylcog <- function(
  beta_data,
  weights_path = "inst/extdata/methylcog_29cpg_weights.csv",
  scaling_path = "inst/extdata/methylcog_scaling_parameters.csv",
  score_scalers_path = "inst/extdata/methylcog_score_scalers.csv",
  cpgs_in = c("columns", "rows"),
  id_col = NULL
) {
  cpgs_in <- match.arg(cpgs_in)

  weights <- read.csv(weights_path, stringsAsFactors = FALSE)
  scaling <- read.csv(scaling_path, stringsAsFactors = FALSE)
  score_scalers <- read.csv(score_scalers_path, stringsAsFactors = FALSE)

  required_weight_cols <- c("CpG", "weight")
  required_scaling_cols <- c("CpG", "training_mean", "training_sd")
  required_score_scaler_cols <- c("mu_score", "sd_score")

  if (!all(required_weight_cols %in% names(weights))) {
    stop("weights file must contain columns: CpG and weight")
  }

  if (!all(required_scaling_cols %in% names(scaling))) {
    stop("scaling file must contain columns: CpG, training_mean, and training_sd")
  }

  if (!all(required_score_scaler_cols %in% names(score_scalers))) {
    stop("score scaler file must contain columns: mu_score and sd_score")
  }

  if (nrow(score_scalers) != 1) {
    stop("score scaler file should contain exactly one row.")
  }

  score_center <- score_scalers$mu_score[1]
  score_scale <- score_scalers$sd_score[1]

  if (!is.finite(score_center) || !is.finite(score_scale) || score_scale == 0) {
    stop("Invalid score-level scaling values.")
  }

  score_info <- merge(weights, scaling, by = "CpG", all.x = TRUE)
  
if (nrow(score_info) != 29) {
  warning(
    "The scoring files contain ",
    nrow(score_info),
    " CpGs. The published MethylCog score expects 29 CpGs."
  )
}
  if (anyDuplicated(score_info$CpG)) {
    stop("Duplicate CpGs found after merging weights and scaling files.")
  }

  if (any(is.na(score_info$training_mean)) || any(is.na(score_info$training_sd))) {
    missing_scaling <- score_info$CpG[
      is.na(score_info$training_mean) | is.na(score_info$training_sd)
    ]
    stop(
      "Scaling parameters are missing for these CpGs: ",
      paste(missing_scaling, collapse = ", ")
    )
  }

  if (any(score_info$training_sd == 0, na.rm = TRUE)) {
    stop("At least one CpG has training_sd = 0, which prevents standardization.")
  }

  if (cpgs_in == "rows") {
    beta_data <- as.data.frame(t(beta_data), stringsAsFactors = FALSE)
  } else {
    beta_data <- as.data.frame(beta_data, stringsAsFactors = FALSE)
  }

  sample_ids <- NULL

  if (!is.null(id_col)) {
    if (!id_col %in% names(beta_data)) {
      stop("id_col was specified but was not found in beta_data.")
    }
    sample_ids <- beta_data[[id_col]]
    beta_data[[id_col]] <- NULL
  } else {
    sample_ids <- rownames(beta_data)
    if (is.null(sample_ids) || all(sample_ids == as.character(seq_len(nrow(beta_data))))) {
      sample_ids <- paste0("sample_", seq_len(nrow(beta_data)))
    }
  }

  required_cpgs <- score_info$CpG
  available_cpgs <- intersect(required_cpgs, names(beta_data))
  missing_cpgs <- setdiff(required_cpgs, names(beta_data))
  
if (length(missing_cpgs) > 0) {
  warning(
    length(missing_cpgs),
    " of ",
    length(required_cpgs),
    " required CpGs are missing from beta_data. Missing CpGs will be set to 0 after standardization, equivalent to the training-set mean."
  )
}
  standardized_matrix <- matrix(
    0,
    nrow = nrow(beta_data),
    ncol = length(required_cpgs)
  )

  colnames(standardized_matrix) <- required_cpgs

  for (i in seq_along(required_cpgs)) {
    cpg <- required_cpgs[i]

    if (cpg %in% names(beta_data)) {
      values <- suppressWarnings(as.numeric(beta_data[[cpg]]))
      standardized_values <- (values - score_info$training_mean[i]) /
        score_info$training_sd[i]

      standardized_values[!is.finite(standardized_values)] <- 0
      standardized_matrix[, i] <- standardized_values
    }
  }

  methylcog_raw <- as.numeric(standardized_matrix %*% score_info$weight)
  methylcog_z <- (methylcog_raw - score_center) / score_scale

  scores <- data.frame(
    sample_id = sample_ids,
    methylcog_raw = methylcog_raw,
    methylcog_z = methylcog_z,
    n_cpgs_expected = length(required_cpgs),
    n_cpgs_available = length(available_cpgs),
    n_cpgs_missing = length(missing_cpgs),
    percent_cpgs_missing = round(length(missing_cpgs) / length(required_cpgs) * 100, 2),
    stringsAsFactors = FALSE
  )

  missing_cpg_report <- data.frame(
    missing_cpg = missing_cpgs,
    stringsAsFactors = FALSE
  )

  return(
    list(
      scores = scores,
      missing_cpgs = missing_cpg_report,
      cpgs_used = score_info
    )
  )
}
