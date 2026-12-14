if (length(list.files("vendored_data", all.files = TRUE, no.. = TRUE)) <= 0) {
    url <- "https://www.kaggle.com/api/v1/datasets/download/uom190346a/water-quality-and-potability" # nolint
    download.file(url, destfile = "dataset.zip", mode = "wb")
    unzip("dataset.zip", exdir = "vendored_data")
    file.remove("dataset.zip")
}
