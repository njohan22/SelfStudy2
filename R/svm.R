#' SVM RBF Hyperparameter Tuning and Finalization
#'
#' This function performs hyperparameter tuning for a Support Vector Machine (SVM)
#' model with a Radial Basis Function (RBF) kernel. It selects the best
#' parameters for \code{cost} and \code{rbf_sigma} and returns a fitted workflow.
#'
#' @param train_data A data frame or tibble containing the training data.
#' @param folds A cross-validation object (e.g., \code{vfold_cv}) used for tuning.
#' @param formula A formula specifying the outcome and predictors.
#'
#' @return A fitted workflow object finalized with the best \code{cost} and
#'   \code{rbf_sigma} values and trained on the full training set.
#'
#' @importFrom parsnip svm_rbf set_engine set_mode
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom tune tune tune_grid select_best finalize_workflow collect_metrics
#' @importFrom dials grid_regular cost rbf_sigma
#' @importFrom yardstick metric_set accuracy
#' @importFrom recipes recipe
#' @importFrom generics fit
#' @importFrom magrittr %>%
#'
#' @export
#'
#' @examples
#' # svm_results <- fit_svm_final(peng_train, cv_folds, species ~ .)
fit_svm_final = function(train_data, folds, formula) {

  # 1. Define the SVM RBF model with tuning placeholders
  svm_mod <-
    parsnip::svm_rbf(
      cost = tune::tune(),
      rbf_sigma = tune::tune()
    ) %>%
    parsnip::set_engine("kernlab") %>%
    parsnip::set_mode("classification")

  # 2. Define the initial workflow
  svm_wf <-
    workflows::workflow() %>%
    workflows::add_model(svm_mod) %>%
    workflows::add_recipe(recipes::recipe(formula, data = train_data))

  # 3. Create tuning grid and perform grid search
  svm_grid <- dials::grid_regular(
    dials::cost(),
    dials::rbf_sigma(),
    levels = 5
  )

  svm_res <-
    tune::tune_grid(
      svm_wf,
      resamples = folds,
      grid = svm_grid,
      metrics = yardstick::metric_set(yardstick::accuracy)
    )

  # 4. Select best hyperparameters and finalize workflow
  best_svm <- tune::select_best(svm_res, metric = "accuracy")
  # RETTET: finalize_workflow kaldes fra tune
  final_svm_wf <- tune::finalize_workflow(svm_wf, best_svm)

  # 5. Fit the final workflow to the entire training set
  final_fit <- generics::fit(final_svm_wf, data = train_data)

  return(final_fit)
}
