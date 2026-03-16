#' Random Forest Hyperparameter Tuning and Finalization
#'
#' @param train_data A data frame or tibble containing the training data.
#' @param folds A cross-validation object used for tuning.
#' @param formula A formula specifying the outcome and predictors.
#' @return A fitted workflow object.
#'
#' @importFrom parsnip rand_forest set_engine set_mode
#' @importFrom workflows workflow add_model add_recipe
#' @importFrom tune tune tune_grid select_best finalize_workflow
#' @importFrom dials grid_regular mtry min_n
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
#' random_forest_final(train_data, folds, species ~ .)
random_forest_final = function(train_data, folds, formula) {

  rf_mod <- parsnip::rand_forest(
    mtry = tune::tune(),
    min_n = tune::tune(),
    trees = 1000
  ) %>%
    parsnip::set_engine("ranger", importance = "impurity") %>%
    parsnip::set_mode("classification")

  rf_wf <- workflows::workflow() %>%
    workflows::add_model(rf_mod) %>%
    workflows::add_recipe(recipes::recipe(formula, data = train_data))

  rf_grid <- dials::grid_regular(
    dials::mtry(range = c(1, 6)),
    dials::min_n(),
    levels = 5
  )

  rf_res <- tune::tune_grid(
    rf_wf,
    resamples = folds,
    grid = rf_grid,
    metrics = yardstick::metric_set(yardstick::accuracy)
  )

  best_rf <- tune::select_best(rf_res, metric = "accuracy")

  final_rf_wf <- tune::finalize_workflow(rf_wf, best_rf)

  final_fit <- generics::fit(final_rf_wf, data = train_data)
  return(final_fit)
}
