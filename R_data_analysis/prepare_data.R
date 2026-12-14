# ============================================================================
# prepare_data.R
# Clean and prepare the water potability dataset for modeling.
# Steps (base R only):
#   1. Load raw data
#   2. Report raw dimensions and missing values
#   3. Drop rows with any missing (NA) values
#   4. Split features from target (Potability)
#   5. Z-standardize numeric features: (x - mean) / sd
#   6. Recombine standardized features with target
#   7. Save prepared dataset to CSV
#   8. Save standardization parameters (mean, sd) for reference
# ============================================================================

# ---- 1. Load raw data -------------------------------------------------------
data_path <- "vendored_data/water_potability.csv"
df <- read.csv(data_path, stringsAsFactors = FALSE)

cat("=== STEP 1: RAW DATA LOADED ===\n")
cat("File:", data_path, "\n")
cat("Dimensions:", nrow(df), "rows x", ncol(df), "columns\n")
cat("Column names:", paste(colnames(df), collapse = ", "), "\n\n")

# ---- 2. Missing value report ------------------------------------------------
cat("=== STEP 2: MISSING VALUE REPORT ===\n")
missing_counts <- sapply(df, function(x) sum(is.na(x)))
print(missing_counts)
cat("Total missing values:", sum(missing_counts), "\n")
cat("Rows with at least one missing value:", sum(!complete.cases(df)), "\n\n")

# ---- 3. Drop rows with any missing values -----------------------------------
cat("=== STEP 3: DROPPING ROWS WITH MISSING VALUES ===\n")
df_clean <- na.omit(df)
cat("Rows before:", nrow(df), "\n")
cat("Rows after:", nrow(df_clean), "\n")
cat("Rows removed:", nrow(df) - nrow(df_clean), "\n\n")

# ---- 4. Split features and target -------------------------------------------
cat("=== STEP 4: SPLIT FEATURES AND TARGET ===\n")
target_col  <- "Potability"
feature_cols <- setdiff(colnames(df_clean), target_col)

X <- df_clean[, feature_cols, drop = FALSE]   # features only
y <- df_clean[, target_col, drop = TRUE]      # target vector

cat("Number of features:", length(feature_cols), "\n")
cat("Feature columns:", paste(feature_cols, collapse = ", "), "\n")
cat("Target column:", target_col, "\n\n")

# ---- 5. Z-standardize features ----------------------------------------------
cat("=== STEP 5: Z-STANDARDIZE FEATURES ===\n")
cat("Formula: (x - mean) / sd  (applied to each feature column)\n")

feature_means <- sapply(X, mean, na.rm = TRUE)
feature_sds   <- sapply(X, sd,   na.rm = TRUE)

# Standardize each column
X_std <- as.data.frame(lapply(seq_along(X), function(i) {
  (X[[i]] - feature_means[i]) / feature_sds[i]
}))
colnames(X_std) <- feature_cols

# Verify standardization (means ~ 0, sds ~ 1)
cat("\nCheck: mean of each standardized feature (should be ~0):\n")
print(round(sapply(X_std, mean), 6))
cat("\nCheck: sd of each standardized feature (should be ~1):\n")
print(round(sapply(X_std, sd), 6))

# ---- 6. Recombine with target -----------------------------------------------
cat("\n=== STEP 6: RECOMBINE WITH TARGET ===\n")
df_prepared <- cbind(X_std, Potability = y)

# Put target column last (already is, but make explicit)
df_prepared <- df_prepared[, c(feature_cols, target_col)]

cat("Prepared data dimensions:", nrow(df_prepared), "rows x", ncol(df_prepared),
    "columns\n")
cat("Target distribution:\n")
print(table(df_prepared$Potability))
cat("\nFirst 6 rows of prepared data:\n")
print(head(df_prepared))

# ---- 7. Save prepared dataset -----------------------------------------------
cat("\n=== STEP 7: SAVING PREPARED DATASET ===\n")
if (!dir.exists("ready_data")) dir.create("ready_data")
out_path <- "ready_data/water_potability_prepared.csv"
write.csv(df_prepared, out_path, row.names = FALSE)

cat("Prepared dataset saved to:", out_path, "\n")
cat("Dimensions:", nrow(df_prepared), "rows x", ncol(df_prepared), "columns\n\n")

# ---- 8. Save standardization parameters -------------------------------------
cat("=== STEP 8: SAVING STANDARDIZATION PARAMETERS ===\n")
std_params <- data.frame(
  feature = feature_cols,
  mean = feature_means,
  sd   = feature_sds,
  stringsAsFactors = FALSE
)
params_path <- "ready_data/standardization_params.csv"
write.csv(std_params, params_path, row.names = FALSE)
cat("Standardization parameters saved to:", params_path, "\n")
cat("Use these to standardize new data with the same (mean, sd).\n")

cat("\n=== PREPARATION COMPLETE ===\n")
