#' Random Forest Hyperparameter Tuning and Finalization
#'
#' This function performs hyperparameter tuning for a Random Forest model,
#' selects the best parameters based on accuracy, and returns the finalized
#' and fitted workflow.
#'
#' @param train_data A data frame or tibble containing the training data.
#' @param folds A cross-validation object (e.g., \code{vfold_cv}) used for tuning.
#' @param formula A formula specifying the outcome and predictors.
#'
#' @return A fitted workflow object that has been finalized with the best
#'   hyperparameters and trained on the full training set.
#'
#' @importFrom parsnip rand_forest set_engine set_mode
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom tune tune tune_grid select_best finalize_workflow collect_metrics
#' @importFrom dials grid_regular mtry min_n
#' @importFrom yardstick metric_set accuracy
#' @importFrom recipes recipe
#' @importFrom generics fit
#' @importFrom magrittr %>%
#'
#' @export
#'
#' @examples
#' # results <- random_forest_final(peng_train, cv_folds, species ~ .)
random_forest_final = function(train_data, folds, formula) {

  # 1. Define the model with tuning placeholders
  rf_mod <-
    parsnip::rand_forest(
      mtry = tune::tune(),
      min_n = tune::tune(),
      trees = 1000
    ) %>%
    parsnip::set_engine("ranger", importance = "impurity") %>%
    parsnip::set_mode("classification")

  # 2. Define the initial workflow
  rf_wf <-
    workflows::workflow() %>%
    workflows::add_model(rf_mod) %>%
    workflows::add_recipe(recipes::recipe(formula, data = train_data))

  # 3. Create tuning grid and perform grid search
  rf_grid <- dials::grid_regular(
    dials::mtry(range = c(1, 6)),
    dials::min_n(),
    levels = 5
  )

  rf_res <-
    tune::tune_grid(
      rf_wf,
      resamples = folds,
      grid = rf_grid,
      metrics = yardstick::metric_set(yardstick::accuracy)
    )

  # 4. Select best hyperparameters and finalize workflow
  best_rf <- tune::select_best(rf_res, metric = "accuracy")
  # RETTET: finalize_workflow kaldes fra tune
  final_rf_wf <- tune::finalize_workflow(rf_wf, best_rf)

  # 5. Fit the final workflow to the entire training set
  final_fit <- generics::fit(final_rf_wf, data = train_data)

  return(final_fit)
}
