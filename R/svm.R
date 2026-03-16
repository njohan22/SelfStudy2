#' SVM RBF Hyperparameter Tuning and Finalization
#'
#' @param train_data A data frame or tibble containing the training data.
#' @param folds A cross-validation object used for tuning.
#' @param formula A formula specifying the outcome and predictors.
#' @return A fitted workflow object.
#'
#' @importFrom parsnip svm_rbf set_engine set_mode
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom tune tune tune_grid select_best finalize_workflow
#' @importFrom dials grid_regular cost rbf_sigma
#' @importFrom yardstick metric_set accuracy
#' @importFrom recipes recipe
#' @importFrom generics fit
#' @importFrom magrittr %>%
#' @export
#' @examples
#' library(palmerpenguins)
#' library(rsample)
#' data <- na.omit(penguins)
#' split <- initial_split(data, prop = 0.8)
#' train_data <- training(split)
#' folds <- vfold_cv(train_data, v = 2)
#' fit_svm_final(train_data, folds, species ~ .)
fit_svm_final = function(train_data, folds, formula) {

  svm_mod <- parsnip::svm_rbf(
    cost = tune::tune(),
    rbf_sigma = tune::tune()
  ) %>%
    parsnip::set_engine("kernlab") %>%
    parsnip::set_mode("classification")

  svm_wf <- workflows::workflow() %>%
    workflows::add_model(svm_mod) %>%
    workflows::add_recipe(recipes::recipe(formula, data = train_data))

  svm_grid <- dials::grid_regular(dials::cost(), dials::rbf_sigma(), levels = 5)

  svm_res <- tune::tune_grid(
    svm_wf,
    resamples = folds,
    grid = svm_grid,
    metrics = yardstick::metric_set(yardstick::accuracy)
  )

  best_svm <- tune::select_best(svm_res, metric = "accuracy")

  final_svm_wf <- tune::finalize_workflow(svm_wf, best_svm)

  final_fit <- generics::fit(final_svm_wf, data = train_data)
  return(final_fit)
}
