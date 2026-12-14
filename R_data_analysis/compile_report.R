# ============================================================================
# compile_report.R
# Quick script to compile the R Markdown report to HTML.
# ============================================================================

if (!requireNamespace("rmarkdown", quietly = TRUE)) {
  stop("Package 'rmarkdown' is not installed. Install it first: install.packages('rmarkdown')")
}

rmarkdown::render("report.Rmd", output_file = "report.html")

cat("\nReport compiled successfully: report.html\n")
