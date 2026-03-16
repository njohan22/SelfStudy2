#' Multinomial Logistic Regression Workflow
#'
#' This function creates a workflow for multinomial logistic regression,
#' fits it using cross-validation resamples, and returns the performance metrics.
#'
#' @param train_data A data frame or tibble containing the training data.
#' @param folds A cross-validation object (e.g., from \code{vfold_cv}).
#' @param formula A formula specifying the outcome and predictors (e.g., \code{species ~ .}).
#'
#' @return A tibble of performance metrics (accuracy, etc.).
#'
#' @importFrom parsnip multinom_reg set_engine set_mode
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom recipes recipe step_zv step_dummy step_normalize all_predictors all_nominal_predictors all_numeric_predictors
#' @importFrom tune fit_resamples collect_metrics
#' @importFrom yardstick metric_set accuracy
#' @export
#' @examples
#' library(palmerpenguins)
#' library(rsample)
#' data <- na.omit(penguins)
#' folds <- vfold_cv(data, v = 2)
#' fit_multinom_resamples(data, folds, species ~ .)
fit_multinom_resamples = function(train_data, folds, formula) {

  # 1. Define the model
  log_mod <-
    parsnip::multinom_reg() %>%
    parsnip::set_engine("nnet") %>%
    parsnip::set_mode("classification")

  # 2. Define the recipe and workflow
  log_wf <-
    workflows::workflow() %>%
    workflows::add_model(log_mod) %>%
    workflows::add_recipe(
      recipes::recipe(formula, data = train_data) %>%
        recipes::step_zv(recipes::all_predictors()) %>%
        recipes::step_dummy(recipes::all_nominal_predictors()) %>%
        recipes::step_normalize(recipes::all_numeric_predictors())
    )

  # 3. Fit resamples
  log_res <-
    tune::fit_resamples(
      log_wf,
      resamples = folds,
      metrics = yardstick::metric_set(yardstick::accuracy)
    )

  # 4. Return collected metrics
  return(tune::collect_metrics(log_res))
}
