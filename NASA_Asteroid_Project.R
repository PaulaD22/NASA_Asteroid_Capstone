
# Specify the CRAN repository for automatic package installation
options(repos = c(CRAN = "https://cloud.r-project.org"))


## ----data-import----------------------------------------------------------------------------------------------------------
# Import the NASA asteroid dataset
asteroids <- read.csv("sbdb_query_results.csv")

# Verify the dimensions of the dataset
dim(asteroids)

# Display the column names
names(asteroids)


## ----data-inspection------------------------------------------------------------------------------------------------------
# Examine the structure and data types
str(asteroids)

# Display the first six observations
head(asteroids)

# Generate descriptive statistics
summary(asteroids)


## ----data-quality---------------------------------------------------------------------------------------------------------
# Count missing values in each column
colSums(is.na(asteroids))

# Count duplicate records
sum(duplicated(asteroids))

# Count duplicate asteroid identifiers
sum(duplicated(asteroids$spkid))

# Examine the target variable distribution
table(asteroids$pha, useNA = "ifany")

# Calculate the percentage of each classification
prop.table(table(asteroids$pha)) * 100


## ----data-cleaning--------------------------------------------------------------------------------------------------------
# Retain only asteroids with known hazard classifications
asteroids_clean <- subset(asteroids, pha %in% c("Y", "N"))

# Convert the target variable to a categorical factor
asteroids_clean$pha <- factor(asteroids_clean$pha,
                              levels = c("N", "Y"))

# Verify the dimensions of the cleaned dataset
dim(asteroids_clean)

# Verify the classification counts
table(asteroids_clean$pha)

# Calculate the updated classification percentages
prop.table(table(asteroids_clean$pha)) * 100


## ----hazard-distribution--------------------------------------------------------------------------------------------------
# Count asteroids by hazard classification
hazard_counts <- table(asteroids_clean$pha)

# Create a bar chart of the classifications
barplot(hazard_counts,
        names.arg = c("Non-Hazardous", "Potentially Hazardous"),
        col = c("steelblue", "tomato"),
        main = "Distribution of Asteroid Hazard Classifications",
        xlab = "Hazard Classification",
        ylab = "Number of Asteroids")


## ----load-packages--------------------------------------------------------------------------------------------------------
# Install caret if it is not already installed
if (!require("caret")) {
  install.packages("caret")
}

# Load the caret package
library(caret)

## ----data-partition-------------------------------------------------------------------------------------------------------

# Set the random seed for reproducibility
set.seed(1)

# Create a stratified 80/20 data partition
train_index <- createDataPartition(asteroids_clean$pha,
                                   p = 0.80,
                                   list = FALSE)

# Create the training dataset
train_data <- asteroids_clean[train_index, ]

# Create the test dataset
test_data <- asteroids_clean[-train_index, ]

# Verify the dimensions of both datasets
dim(train_data)
dim(test_data)

# Verify the classification distribution
prop.table(table(train_data$pha)) * 100
prop.table(table(test_data$pha)) * 100

# Verify that no asteroid appears in both datasets
sum(train_data$spkid %in% test_data$spkid)



## ----predictor-correlation------------------------------------------------------------------------------------------------

# Select candidate numerical predictors
predictor_names <- c("e", "a", "q", "i",
                     "om", "w", "ad", "per")

# Calculate correlations using training data only
correlation_matrix <- cor(train_data[, predictor_names])

# Display the correlation matrix
round(correlation_matrix, 3)



## ----final-predictors-----------------------------------------------------------------------------------------------------

# Define the selected predictor variables
final_predictors <- c("e", "a", "q", "i", "om", "w")

# Create the training dataset for modeling
train_model <- train_data[, c("pha", final_predictors)]

# Create the reserved test dataset for final evaluation
test_model <- test_data[, c("pha", final_predictors)]

# Verify the dimensions of the modeling datasets
dim(train_model)
dim(test_model)

# Verify the selected variable names
names(train_model)

# Check for missing values in the training dataset
colSums(is.na(train_model))



## ----baseline-model-------------------------------------------------------------------------------------------------------

# Identify the majority classification in the training data
majority_class <- names(which.max(table(train_model$pha)))

# Display the majority classification
majority_class

# Generate baseline predictions using the training dataset
baseline_predictions <- factor(
  rep(majority_class, nrow(train_model)),
  levels = c("N", "Y")
)

# Calculate baseline accuracy
baseline_accuracy <- mean(
  baseline_predictions == train_model$pha
)

# Display baseline accuracy
baseline_accuracy

# Generate the baseline confusion matrix
confusionMatrix(baseline_predictions,
                train_model$pha,
                positive = "Y")



## ----logistic-regression--------------------------------------------------------------------------------------------------

# Train the logistic regression model
logistic_model <- glm(
  pha ~ e + a + q + i + om + w,
  data = train_model,
  family = binomial(link = "logit")
)

# Display the model summary
summary(logistic_model)

# Verify that the model converged
logistic_model$converged



## ----logistic-predictions-------------------------------------------------------------------------------------------------

# Generate predicted probabilities using the training data
logistic_probabilities <- predict(
  logistic_model,
  newdata = train_model,
  type = "response"
)

# Convert probabilities into binary classifications
logistic_predictions <- factor(
  ifelse(logistic_probabilities >= 0.50, "Y", "N"),
  levels = c("N", "Y")
)

# Calculate the classification accuracy
logistic_accuracy <- mean(
  logistic_predictions == train_model$pha
)

# Display the classification accuracy
logistic_accuracy

# Generate and store the confusion matrix
logistic_cm <- confusionMatrix(
  logistic_predictions,
  train_model$pha,
  positive = "Y"
)

# Display the confusion matrix and performance statistics
logistic_cm



## ----internal-validation--------------------------------------------------------------------------------------------------

# Set the random seed for reproducibility
set.seed(1)

# Partition the existing training dataset
validation_index <- createDataPartition(
  train_model$pha,
  p = 0.80,
  list = FALSE
)

# Create the model development dataset
development_data <- train_model[validation_index, ]

# Create the internal validation dataset
validation_data <- train_model[-validation_index, ]

# Verify the dimensions of both datasets
dim(development_data)
dim(validation_data)

# Verify the classification distributions
prop.table(table(development_data$pha)) * 100
prop.table(table(validation_data$pha)) * 100


## ----threshold-optimization-----------------------------------------------------------------------------------------------

# Train logistic regression using the development dataset
logistic_dev_model <- glm(
  pha ~ e + a + q + i + om + w,
  data = development_data,
  family = binomial(link = "logit")
)

# Generate probabilities using the internal validation dataset
validation_probabilities <- predict(
  logistic_dev_model,
  newdata = validation_data,
  type = "response"
)

# Define the probability thresholds to evaluate
thresholds <- seq(0.01, 0.50, by = 0.01)

# Evaluate each classification threshold
threshold_results <- do.call(rbind, lapply(thresholds, function(t) {

  predictions <- factor(
    ifelse(validation_probabilities >= t, "Y", "N"),
    levels = c("N", "Y")
  )

  cm <- confusionMatrix(
    predictions,
    validation_data$pha,
    positive = "Y"
  )

  data.frame(
    Threshold = t,
    Accuracy = unname(cm$overall["Accuracy"]),
    Sensitivity = unname(cm$byClass["Sensitivity"]),
    Specificity = unname(cm$byClass["Specificity"]),
    Balanced_Accuracy = unname(cm$byClass["Balanced Accuracy"])
  )
}))

# Identify the threshold with the highest balanced accuracy
best_threshold <- threshold_results[
  which.max(threshold_results$Balanced_Accuracy), ]

# Display the optimal threshold and performance metrics
best_threshold


## ----threshold-visualization----------------------------------------------------------------------------------------------

# Plot balanced accuracy across classification thresholds
plot(
  threshold_results$Threshold,
  threshold_results$Balanced_Accuracy,
  type = "l",
  col = "steelblue",
  lwd = 3,
  ylim = c(0, 1),
  main = "Logistic Regression Threshold Performance",
  xlab = "Classification Threshold",
  ylab = "Performance"
)

# Add sensitivity to the visualization
lines(
  threshold_results$Threshold,
  threshold_results$Sensitivity,
  col = "tomato",
  lwd = 2
)

# Add specificity to the visualization
lines(
  threshold_results$Threshold,
  threshold_results$Specificity,
  col = "darkgreen",
  lwd = 2
)

# Highlight the selected optimal threshold
abline(
  v = best_threshold$Threshold,
  col = "black",
  lty = 2,
  lwd = 2
)

# Add the chart legend
legend(
  "bottomright",
  legend = c("Balanced Accuracy",
             "Sensitivity",
             "Specificity",
             "Optimal Threshold"),
  col = c("steelblue", "tomato", "darkgreen", "black"),
  lty = c(1, 1, 1, 2),
  lwd = c(3, 2, 2, 2),
  bty = "n"
)


## ----optimized-logistic-performance---------------------------------------------------------------------------------------

# Retrieve the optimized classification threshold
optimal_threshold <- best_threshold$Threshold

# Generate classifications using the optimized threshold
optimized_predictions <- factor(
  ifelse(validation_probabilities >= optimal_threshold,
         "Y", "N"),
  levels = c("N", "Y")
)

# Generate the optimized confusion matrix
optimized_logistic_cm <- confusionMatrix(
  optimized_predictions,
  validation_data$pha,
  positive = "Y"
)

# Display the confusion matrix and performance statistics
optimized_logistic_cm


## ----logistic-roc-auc-----------------------------------------------------------------------------------------------------

# Install pROC if it is not already installed
if (!require("pROC")) {
  install.packages("pROC")
}

# Load the pROC package
library(pROC)

# Generate the ROC curve using internal validation data
logistic_roc <- roc(
  response = validation_data$pha,
  predictor = validation_probabilities,
  levels = c("N", "Y"),
  direction = "<"
)

# Calculate the Area Under the Curve
logistic_auc <- auc(logistic_roc)

# Display the AUC value
logistic_auc

# Plot the ROC curve
plot(
  logistic_roc,
  col = "steelblue",
  lwd = 3,
  main = "Logistic Regression ROC Curve",
  print.auc = TRUE,
  legacy.axes = TRUE
)


## ----random-forest-setup--------------------------------------------------------------------------------------------------

# Install randomForest if it is not already installed
if (!require("randomForest")) {
  install.packages("randomForest")
}

# Load the randomForest package
library(randomForest)

# Verify the installed package version
packageVersion("randomForest")



## ----random-forest-training-----------------------------------------------------------------------------------------------

# Set the random seed for reproducibility
set.seed(1)

# Train the initial Random Forest classification model
random_forest_model <- randomForest(
  pha ~ e + a + q + i + om + w,
  data = development_data,
  ntree = 500,
  mtry = 2,
  importance = TRUE
)

# Display the Random Forest model summary
print(random_forest_model)



## ----random-forest-predictions--------------------------------------------------------------------------------------------

# Generate predicted probabilities for the positive class
rf_validation_probabilities <- predict(
  random_forest_model,
  newdata = validation_data,
  type = "prob"
)[, "Y"]

# Generate classifications using the default threshold
rf_validation_predictions <- factor(
  ifelse(rf_validation_probabilities >= 0.50,
         "Y", "N"),
  levels = c("N", "Y")
)

# Generate the Random Forest confusion matrix
rf_validation_cm <- confusionMatrix(
  rf_validation_predictions,
  validation_data$pha,
  positive = "Y"
)

# Display the confusion matrix and performance statistics
rf_validation_cm



## ----random-forest-threshold----------------------------------------------------------------------------------------------

# Evaluate alternative classification thresholds
rf_threshold_results <- sapply(thresholds, function(t) {
  predictions <- factor(
    ifelse(rf_validation_probabilities >= t, "Y", "N"),
    levels = c("N", "Y")
  )

  confusionMatrix(predictions, validation_data$pha,
                  positive = "Y")$byClass["Balanced Accuracy"]
})

# Identify the best classification threshold
rf_best_threshold <- thresholds[which.max(rf_threshold_results)]

# Display the best threshold and balanced accuracy
rf_best_threshold
max(rf_threshold_results)



## ----model-comparison-----------------------------------------------------------------------------------------------------

# Compare model performance using balanced accuracy
model_comparison <- data.frame(
  Model = c("Baseline", "Logistic Regression", "Random Forest"),
  Balanced_Accuracy = c(
    0.50,
    max(threshold_results$Balanced_Accuracy),
    max(rf_threshold_results)
  )
)

# Display the model comparison
model_comparison



## ----final-model-evaluation-----------------------------------------------------------------------------------------------

# Set the random seed for reproducibility
set.seed(1)

# Retrain the selected model using all training data
final_model <- randomForest(
  pha ~ e + a + q + i + om + w,
  data = train_model,
  ntree = 500,
  mtry = 2
)

# Generate probabilities using the reserved test dataset
final_probabilities <- predict(
  final_model,
  newdata = test_model,
  type = "prob"
)[, "Y"]

# Apply the previously selected threshold
final_predictions <- factor(
  ifelse(final_probabilities >= rf_best_threshold, "Y", "N"),
  levels = c("N", "Y")
)

# Evaluate final model performance
final_cm <- confusionMatrix(
  final_predictions,
  test_model$pha,
  positive = "Y"
)

final_cm


