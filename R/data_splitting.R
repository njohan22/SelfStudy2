#' Split Dataset and Create Cross-Validation Folds
#'
#' This function performs an initial stratified split of a dataset into training
#' and testing sets. Additionally, it creates 10-fold cross-validation sets
#' (folds) from the training data.
#'
#' @param data A data frame or tibble to be split (e.g., \code{penguins}).
#' @param data_strata The character name of the variable to be used for
#'   stratified sampling (e.g., "species").
#'
#' @return An S3 object containing three elements:
#' \item{train}{The training dataset (tibble).}
#' \item{test}{The testing dataset (tibble).}
#' \item{folds}{A 10-fold cross-validation object (\code{vfold_cv}) derived from the training set.}
#'
#' @importFrom rsample initial_split training testing vfold_cv
#' @export
#'
#' @examples
#' # Loading the dataset
#' library(palmerpenguins)
#' library(rsample)
#'
#' # Splitting the data and creating folds based on species
#' results <- data_split(penguins, "species")
#'
#' # Accessing the resulting sets
#' train_penguins <- results$train
#' test_penguins <- results$test
#' cv_folds <- results$folds
data_split = function(data, data_strata) {
  # Perform the initial split with stratification
  data_initial_split = rsample::initial_split(data, strata = data_strata)

  # Extract training and testing sets
  data_train = rsample::training(data_initial_split)
  data_test = rsample::testing(data_initial_split)

  # Create 10-fold cross-validation folds from the training set
  folds = rsample::vfold_cv(data_train, v = 10, strata = data_strata)
  obj = list(train = data_train, test = data_test, folds = folds)
  class(obj) = "data_split"

  # Return as a list to ensure accessibility
  return(obj)
}


