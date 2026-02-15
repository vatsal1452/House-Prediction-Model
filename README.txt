================================================================================
HOUSE PRICE PREDICTION - ML WORKSHOP
Complete Documentation with Detailed Explanations
================================================================================

TABLE OF CONTENTS:
1. Libraries & Their Purpose
2. Data Loading & Exploration
3. Handling Missing Values
4. Data Preprocessing
5. Dimensionality Reduction (PCA)
6. Machine Learning Models
7. Model Training & Evaluation
8. FastAPI Implementation
9. Project Structure

================================================================================
1. LIBRARIES & THEIR PURPOSE
================================================================================

A. DATA MANIPULATION & ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

PANDAS (pd)
───────────
Purpose: Data manipulation and analysis
Key Functions:
  • read_csv() - Load CSV files into DataFrame
  • DataFrame - 2D table structure (rows & columns)
  • head() - Show first 5 rows
  • tail() - Show last 5 rows
  • describe() - Get statistical summary (mean, std, min, max, quartiles)
  • info() - Get column info (names, types, null counts)
  • select_dtypes() - Filter columns by data type
  • isnull() - Check for missing values
  • duplicated() - Find duplicate rows
  • drop() - Remove rows or columns

Why Use It: Pandas is industry standard for data preprocessing. Makes working
with tabular data intuitive and fast.

Example:
  df = pd.read_csv("train.csv")
  df.head()  # Displays first 5 rows
  df.describe()  # Statistical summary


NUMPY (np)
──────────
Purpose: Numerical computing with N-dimensional arrays
Key Functions:
  • array() - Create arrays
  • linspace() - Generate evenly spaced numbers
  • mean(), std(), sum() - Statistical operations
  • reshape() - Change array dimensions
  • log() - Natural logarithm
  • exp() - Exponential function

Why Use It: NumPy is faster than Python lists for numerical operations.
Foundational library for all scientific computing.

Example:
  x = np.array([1, 2, 3, 4, 5])
  mean = np.mean(x)  # Returns 3


B. VISUALIZATION LIBRARIES
───────────────────────────

MATPLOTLIB (plt)
────────────────
Purpose: Static, vector-based data visualization
Key Functions:
  • plot() - Line plots
  • scatter() - Scatter plots
  • bar() - Bar charts
  • hist() - Histograms
  • subplots() - Create multiple plots
  • Figure, Axes - Control plot appearance

Why Use It: Low-level control over every aspect of plots. Building block for
other libraries.

Example:
  plt.plot([1, 2, 3], [1, 4, 9])
  plt.title("Simple Plot")
  plt.show()


SEABORN (sns)
──────────────
Purpose: Statistical data visualization built on Matplotlib
Key Functions:
  • distplot() - Distribution plot (histogram + KDE curve)
  • heatmap() - Correlation heatmap
  • boxplot() - Box-and-whisker plots
  • barplot() - Bar plots with aggregation
  • pairplot() - Pairwise relationships

Why Use It: More attractive plots with less code. Better for statistical
visualization. Built on Matplotlib so can use Matplotlib functions.

Example:
  sns.distplot(data['SalePrice'])  # Shows distribution with KDE overlay


C. STATISTICAL ANALYSIS
────────────────────────

SCIPY.STATS (stats)
────────────────────
Purpose: Statistical functions and distributions
Key Functions:
  • norm.fit() - Fit normal distribution to data
  • norm.pdf() - Normal probability density function
  • pearsonr() - Correlation coefficient
  • shapiro() - Test for normality

Why Use It: Advanced statistical analysis, distribution fitting, hypothesis
testing.

Example:
  mu, sigma = stats.norm.fit(data['SalePrice'])  # Get mean & std of normal dist


D. MACHINE LEARNING
────────────────────

SCIKIT-LEARN (sklearn)
──────────────────────
Purpose: Complete ML library for preprocessing, modeling, and evaluation

PREPROCESSING MODULES:
  • StandardScaler - Normalize features (mean=0, std=1)
  • LabelEncoder - Convert categorical to numeric
  • KNNImputer - Fill missing values using k-nearest neighbors
  • SimpleImputer - Fill missing values with mean/median/mode

DECOMPOSITION MODULES:
  • PCA - Principal Component Analysis for dimensionality reduction

MODEL SELECTION MODULES:
  • train_test_split - Split data for training & testing

REGRESSION MODELS:
  • LinearRegression - Simple linear relationship
  • RandomForestRegressor - Ensemble of decision trees
  • GradientBoostingRegressor - Sequential boosting of trees

Why Use It: Most popular ML library. Standardized API across all algorithms.
Excellent documentation.

Example:
  from sklearn.linear_model import LinearRegression
  model = LinearRegression()
  model.fit(X_train, y_train)
  predictions = model.predict(X_test)


E. MODEL SERIALIZATION
───────────────────────

JOBLIB
───────
Purpose: Save and load trained models
Key Functions:
  • dump() - Save model to disk
  • load() - Load model from disk

Why Use It: Trains model once, saves it, reuse across applications without
retraining.

Example:
  joblib.dump(model, "house_price_model.pkl")
  loaded_model = joblib.load("house_price_model.pkl")
  predictions = loaded_model.predict(X_test)


F. OTHER UTILITIES
────────────────────

WARNINGS
π───────
Purpose: Control warning messages
Key Functions:
  • filterwarnings('ignore') - Suppress warnings

Why Use It: Keep output clean during development. Some libraries show warnings
that aren't critical.


================================================================================
2. DATA LOADING & EXPLORATION
================================================================================

STEP 1: LOAD DATA
─────────────────
Code:
  df = pd.read_csv("train.csv")
  data = df

What Happens:
  • Reads CSV file (comma-separated values) into memory
  • Creates DataFrame (2D table: rows × columns)
  • 'data' is reference to same DataFrame

Result: df and data point to same object with all house data


STEP 2: INITIAL EXPLORATION
────────────────────────────
Code:
  df.head()       # First 5 rows
  df.tail()       # Last 5 rows
  df.describe()   # Statistical summary
  df.shape        # Dimensions (rows, cols)
  df.info()       # Column info

What Happens:
  • head() shows data structure and first few entries
  • tail() shows data at end (check for anomalies)
  • describe() shows: count, mean, std dev, min, 25%, 50%, 75%, max
  • shape returns tuple (1460, 81) = 1460 rows, 81 columns
  • info() shows data types and null counts per column

Why Important: Understand data before processing. Check for:
  - Data type correctness
  - Outliers in statistics
  - Missing values extent


STEP 3: IDENTIFY COLUMN TYPES
──────────────────────────────
Code:
  numerical_column = data.select_dtypes(include=['int64','float64']).columns
  categorical_columns = data.select_dtypes(include=['object']).columns

What Happens:
  • select_dtypes() filters columns by data type
  • int64, float64 = Numerical (can do math on them)
  • object = Categorical/Text (strings, categories)

Example Output:
  Numerical: LotFrontage, LotArea, GrLivArea, ..., SalePrice (79 columns)
  Categorical: MSZoning, Street, Alley, LotShape, ..., SaleCondition (20 cols)

Why Important: Different columns need different preprocessing:
  - Numerical: Scale, impute with mean
  - Categorical: Encode to numbers, impute with mode


================================================================================
3. HANDLING MISSING VALUES
================================================================================

DEFINITION:
Missing values (NULL/NaN) are cells with no data. Can cause model errors.
Must be filled/removed before training.

ANALYSIS:
Code:
  numerical_missing = data[numerical_column].isnull().sum()
  numerical_missing = numerical_missing[numerical_missing > 0]
  numerical_missing.sort_values(ascending=False, inplace=True)

Explanation:
  • .isnull() returns True/False for each cell
  • .sum() counts True values per column
  • [numerical_missing > 0] filters to only columns with missing data
  • .sort_values() ranks by count (highest first)

Example Output:
  LotFrontage: 259
  GarageYrBlt: 81
  MasVnrArea: 8


METHOD 1: KNN IMPUTATION (For Numerical Data)
──────────────────────────────────────────────
Code:
  knn_imputer = KNNImputer(n_neighbors=5)
  data[num_col.index] = knn_imputer.fit_transform(data[num_col.index])

What Happens:
  1. KNNImputer finds 5 nearest neighbors to row with missing value
  2. Calculates average of those neighbors' values
  3. Fills missing value with this average
  4. Preserves relationships between features

Example:
  Row 100 has missing LotFrontage
  Find 5 closest houses (by other features like LotArea, GrLivArea)
  Average their LotFrontage = 70
  Fill Row 100's LotFrontage = 70

Why Use:
  • Preserves local structure in data
  • Better than simple mean (knows context)
  • Works well for continuous numerical data

Parameters:
  • n_neighbors=5: Use 5 nearest neighbors (more = smoother, less = faster)


METHOD 2: SIMPLE IMPUTATION (For Categorical Data)
────────────────────────────────────────────────────
Code:
  imputer = SimpleImputer(strategy='most_frequent')
  data[cat_col.index] = imputer.fit_transform(data[cat_col.index])

What Happens:
  1. Finds most common category (mode) for each column
  2. Fills all missing values with this mode
  3. Simple but effective for categorical data

Example:
  Alley column: "Grvl" appears 50 times, "Pave" 41 times, NaN 1460 times
  Mode = "Grvl"
  Fill all missing Alley values with "Grvl"

Why Use:
  • Categories can't be averaged (what's avg of "Grvl" + "Pave"?)
  • Mode represents most common category
  • Doesn't introduce bias

Available Strategies:
  • 'most_frequent' - Most common value
  • 'constant' - User-defined value
  • 'mean', 'median' - For numerical (by filling constant)


VERIFICATION:
After imputation, recheck:
  missing_values = data.isnull().sum()
  missing_values = missing_values[missing_values > 0]

Should show empty (no missing values remaining)


================================================================================
4. DATA PREPROCESSING
================================================================================

PART 1: HANDLE SKEWED TARGET VARIABLE - LOG TRANSFORMATION
───────────────────────────────────────────────────────────

Problem:
  SalePrice distribution is right-skewed (few very expensive houses)
  ML models assume normal distribution
  Skewed data leads to poor model performance

Visualization Before:
  plt.subplots(figsize=(12,9))
  sns.distplot(data['SalePrice'], fit=stats.norm)
  (mu, sigma) = stats.norm.fit(data['SalePrice'])

Shows: Bell-shaped curve shifted right, long tail

Solution: LOG TRANSFORMATION
  data['SalePrice'] = np.log(data['SalePrice'])

What Happens:
  • log(100) = 4.605
  • log(200) = 5.298
  • Large values compress closer together
  • Converts multiplicative relationship to additive

Mathematical Formula:
  y_transformed = ln(y_original)

Effect on Distribution:
  Before: Skewed right, heavy right tail
  After: Nearly normal bell curve, symmetric

Why Works:
  • Properties scale exponentially (doubling price = +0.693 in log scale)
  • Normalizes outliers
  • Improves model interpretability

Note: When predicting, predictions are in log scale
  Predicted log price = 12.4
  Actual price = exp(12.4) = $250,000


PART 2: ENCODE CATEGORICAL VARIABLES
──────────────────────────────────────

Problem:
  Categorical data (strings) can't be used in ML models
  Need to convert to numbers

Code:
  for col in categorical_columns:
      le = LabelEncoder()
      data[col] = le.fit_transform(data[col])

What Happens:
  Creates mapping: Category → Number
  Applies mapping to column

Example:
  MSZoning column values: "RL", "RM", "FV", "RH"
  LabelEncoder creates:
    "FV" → 0
    "RL" → 1
    "RM" → 2
    "RH" → 3
  Replaces all values with numbers

Process:
  1. fit() - Learn all unique categories in column
  2. transform() - Convert categories to numbers
  3. fit_transform() - Do both at once

Limitation:
  Assigned numbers (0,1,2,3) suggest ordering
  LabelEncoder should only use when training & predicting on same encoder

Better Alternative for Production (One-Hot Encoding):
  Would create separate binary columns per category
  "RL" → [1,0,0,0], "RM" → [0,1,0,0], etc.
  No false ordering implied


PART 3: PREPARE DATA FOR MODELING
──────────────────────────────────

Code:
  x = data.drop(['Id','SalePrice'], axis=1).values  # Features
  y = data['SalePrice'].values                       # Target
  scaler = StandardScaler()
  x_scaled = scaler.fit_transform(x)

Step 1: Separate Features (X) & Target (y)
  • Drop 'Id' (irrelevant, just identifier)
  • Drop 'SalePrice' (this is what we predict)
  • Remaining 79 columns = Features (X)
  • 'SalePrice' = Target (y)
  • .values = Convert DataFrame to NumPy array (for ML)

Step 2: FEATURE SCALING with StandardScaler

Problem:
  Features have different ranges:
    • Year: 1800-2024 (224 unit range)
    • SqFt: 0-15,000 (15,000 unit range)
    • Bedrooms: 0-10 (10 unit range)
  
  ML models treat all features equally by default
  Large-range features dominate small-range features
  Example: Distance based models (KNN) affected by scale

Solution: Standardization Formula
  X_standard = (X - mean) / standard_deviation

Process:
  1. Calculate mean of each column
  2. Calculate standard deviation of each column
  3. Subtract mean from every value
  4. Divide by standard deviation

Result After Scaling:
  All features have Mean = 0, Std Dev = 1
  On same scale (-3 to +3 for most values)
  Features treated equally by model

Why Important:
  • Gradient descent converges faster
  • Better model performance
  • Distances become meaningful in feature space

Example:
  GrLivArea: 1500 → (1500 - 1515) / 505 = -0.03  (std units)
  GrLivArea: 2500 → (2500 - 1515) / 505 = +1.94  (std units)

Fit vs Transform:
  • fit() - Calculate mean/std from training data
  • transform() - Apply to new data using learned mean/std
  • fit_transform() - Learn from & apply to same data


================================================================================
5. DIMENSIONALITY REDUCTION - PCA
================================================================================

PROBLEM:
  79 numerical features is "high dimensional"
  More features = More data needed = Slower training = Overfitting risk
  Some features highly correlated (redundant information)

SOLUTION: PRINCIPAL COMPONENT ANALYSIS (PCA)

What PCA Does:
  1. Finds new axes (principal components) that capture variation
  2. Transforms data onto these new axes
  3. Components ordered by importance (how much variance they capture)
  4. Keeps components explaining 95% of variance
  5. Drops remaining components

Mathematical Concept (Simplified):
  Original axes: 79 dimensions (GrLivArea, Bedrooms, ..., GarageArea)
  New axes: Principal components (PC1, PC2, ..., PC20)
  
  PC1 explains most variance (variation in data)
  PC2 explains next most
  etc.

Visual Analogy:
  • 3D data: Looking at 3 variables
  • Can rotate perspective to find 2D view that captures 95% of variation
  • Discard 3rd viewpoint since it adds little info

Code:
  pca = PCA(n_components=0.95)
  x_pca = pca.fit_transform(x_scaled)

Result:
  Original shape: 1460 rows × 79 columns
  PCA shape: 1460 rows × ~20 columns (20 components explain 95% variance)
  Data is now lower-dimensional but retains information

Benefits:
  • Reduces noise (noise often in low-variance dims)
  • Faster model training
  • Prevents overfitting (simpler model)
  • Removes multicollinearity
  • Improves generalization

Variance Explained:
  pca.explained_variance_ratio_ shows % variance per component
  cumsum() shows cumulative variance
  Usually: PC1=35%, PC2=18%, PC3=10%, ... → reaches 95% with 20 PCs

Trade-offs:
  + Simpler model, faster training
  - Loses interpretability (what does PC1 mean in real terms?)
  - Information loss (5% lost)


================================================================================
6. MACHINE LEARNING MODELS
================================================================================

BACKGROUND: LINEAR REGRESSION
──────────────────────────────

Concept: Fit straight line through scatter plot

Equation: y = m*x + b
  • y = Predicted value
  • x = Input feature
  • m = Slope (how much y increases when x increases by 1)
  • b = Intercept (y value when x=0)

Multiple Features (Multiple Linear Regression):
  y = b0 + b1*x1 + b2*x2 + ... + bn*xn
  
  Example:
  Price = 50000 + 100*GrLivArea + 5000*Bedrooms - 2000*Age

How It Works:
  1. Plots all houses in feature-target space
  2. Finds line/plane minimizing total distance from points
  3. Uses least squares method (minimizes sum of squared errors)

Assumptions:
  • Linear relationship (y increases linearly with x)
  • Independent features
  • Normally distributed residuals (prediction errors)

Pros:
  + Simple, interpretable
  + Fast to train
  + Works well for linear relationships

Cons:
  - Can't capture non-linear patterns
  - Sensitive to outliers
  - Poor for house prices (many non-linear relationships)


MODEL 1: LINEAR REGRESSION
═══════════════════════════

Code:
  from sklearn.linear_model import LinearRegression
  model = LinearRegression()
  model.fit(X_train, y_train)

How sklearn Implements:
  1. Solves normal equation: β = (X^T X)^-1 X^T y
  2. Finds coefficients (β) that minimize squared errors
  3. Stores coefficients for prediction

Prediction:
  y_pred = model.predict(X_test)
  Applies: y = b0 + b1*x1 + b2*x2 + ... + bn*xn

Interpretability:
  model.coef_ = [b1, b2, ..., bn]  # Coefficients
  model.intercept_ = b0             # Intercept
  
  Can say: "Each extra sqft increases price by coefficient × amount"

Typical Performance:
  R² Score: 0.60-0.70 (moderate performance)
  Many residuals far from line (poor fit)


MODEL 2: RANDOM FOREST REGRESSOR
═════════════════════════════════

Concept: Multiple decision trees vote on prediction

Architecture:
  1 Random Forest = Multiple Decision Trees

Decision Tree Basics:
  Builds nested if-else statements to predict value
  
  Example:
  IF GrLivArea > 1500
    IF Bedrooms > 3
      Price = 250,000
    ELSE
      Price = 180,000
  ELSE
    IF Bedrooms > 2
      Price = 120,000
    ELSE
      Price = 80,000

How Tree Grows:
  1. Starts with all data (root node)
  2. Finds best split (feature & threshold) by reducing impurity
  3. Splits data into left (true) and right (false) branches
  4. Recursively splits each branch until pure/stopping criteria
  5. Leaf nodes = Final predictions

Single Tree Problems:
  • Overfits to training data (too many branches)
  • High variance (small data change → different tree)
  • Poor generalization

Random Forest Solution:
  Creates multiple trees with randomization:
  
  1. Bootstrap Sampling (Sampling with Replacement):
     Take N random samples from N data points (some sampled multiple times)
     Each tree trained on different sample (different dataset)
  
  2. Random Feature Selection:
     At each split, only consider random subset of features (not all)
     Increases diversity between trees
  
  3. Ensemble Prediction:
     For regression: Average predictions of all trees
     For classification: Majority vote

Code:
  from sklearn.ensemble import RandomForestRegressor
  model = RandomForestRegressor(n_estimators=100)
  model.fit(X_train, y_train)

Parameters:
  • n_estimators=100: Create 100 decision trees
  • max_depth: Maximum tree depth (prevents overfitting)
  • min_samples_split: Minimum samples to split node
  • random_state: Random seed for reproducibility

How Prediction Works:
  1. Each tree predicts price for house
  2. Average all 100 predictions
  3. Final prediction = mean of 100 trees

Example:
  Tree1 predicts: 250,000
  Tree2 predicts: 248,000
  Tree3 predicts: 252,000
  ...Tree100 predicts: 249,500
  Final = Average = 249,850

Feature Importance:
  Shows which features matter most
  Calculated by summing impurity decrease across all splits using that feature

Pros:
  + Captures non-linear relationships (if-then rules can be non-linear)
  + Less prone to overfitting than single tree
  + Handles outliers better
  + Feature importance available
  + Works well with mixed feature types

Cons:
  - Not as interpretable (if-else rules hard to explain)
  - Slower training than linear models
  - More hyperparameters to tune
  - Memory intensive (stores multiple trees)

Typical Performance:
  R² Score: 0.80-0.85 (good performance)
  Much better than single tree


MODEL 3: GRADIENT BOOSTING REGRESSOR
═════════════════════════════════════

Concept: Sequential trees correcting previous trees' mistakes

Core Idea (Boosting):
  1. Train Tree1 on data
  2. Calculate residuals (errors) = Actual - Predicted
  3. Train Tree2 to predict residuals
  4. Calculate new residuals
  5. Train Tree3 on new residuals
  6. ... repeat until no improvement

How It Works Step-by-Step:

Example with House Prices:
  Initial prediction (all houses): 200,000 (mean price)
  
  Iteration 1:
    Train Tree1 to predict actual price
    Tree1 predicts: [220,000, 180,000, 240,000, ...]
    Residuals: [Actual-220k, Actual-180k, Actual-240k, ...]
  
  Iteration 2:
    Train Tree2 on residuals (predict remaining error)
    Tree2 learns: When GrLivArea > 2000, add 30,000
    New predictions: Tree1 + learning_rate × Tree2
    New residuals: Actual - NewPrediction
  
  Iteration 3:
    Train Tree3 on new residuals
    Continue...
  
  Final Prediction: Base + lr×Tree1 + lr×Tree2 + lr×Tree3 + ... + lr×TreeN

Mathematical Formula:
  y_pred = y_mean + lr × f1(x) + lr × f2(x) + lr × f3(x) + ...
  
  lr = learning_rate (how much each tree contributes, typically 0.01-0.1)
  f = Tree function

Why "Gradient" Boosting:
  Uses gradient descent to optimize each tree
  Each tree reduces error in direction of negative gradient
  Sophisticated optimization

Code:
  from sklearn.ensemble import GradientBoostingRegressor
  model = GradientBoostingRegressor(
      n_estimators=100,      # Number of sequential trees
      learning_rate=0.1,     # How much each tree contributes
      max_depth=5,           # Tree depth (usually shallow 3-7)
      loss='squared_error'   # Error metric to optimize
  )
  model.fit(X_train, y_train)

Key Parameters:
  • n_estimators: More trees = potentially better (more iterations)
  • learning_rate: Lower = more trees needed, less overfitting
  • max_depth: Deeper = more complex, usually 3-7 for boosting
  • subsample: Fraction of samples per iteration (adds randomness)

How Prediction Works:
  For new house X:
  1. Get base prediction (mean)
  2. Pass X through Tree1 → gets contribution f1
  3. Pass X through Tree2 → gets contribution f2
  4. ... through TreeN
  5. Sum all: Prediction = Base + lr×f1 + lr×f2 + ... + lr×fN

Example:
  Base: 200,000
  Tree1 contributes: +30,000
  Tree2 contributes: +8,000
  Tree3 contributes: +2,000
  Final: 200,000 + 30,000 + 8,000 + 2,000 = 240,000

Pros:
  + Excellent performance (often best in ML competitions)
  + Captures complex non-linear patterns
  + Less prone to overfitting (controlled by learning_rate)
  + Works well with imbalanced/skewed data
  + Robust to outliers
  + Feature importance available

Cons:
  - Slower training (sequential, can't parallelize)
  - More hyperparameters to tune
  - Risk of overfitting if not tuned properly
  - Not as interpretable as tree structures

Typical Performance:
  R² Score: 0.85-0.90 (excellent performance)
  Usually best of the three models


COMPARISON TABLE:
┌─────────────────────┬────────────┬────────────────┬──────────────────┐
│ Aspect              │ Linear Reg │ Random Forest  │ Gradient Boost   │
├─────────────────────┼────────────┼────────────────┼──────────────────┤
│ Complexity          │ Simple     │ Medium         │ High             │
│ Training Speed      │ Very Fast  │ Fast           │ Slow             │
│ Interpretability    │ High       │ Medium         │ Low              │
│ Non-linear Capture  │ No         │ Yes            │ Yes              │
│ Overfitting Risk    │ Low        │ High (trees)   │ Medium (if tuned)│
│ Typical R² (house)  │ 0.65       │ 0.82           │ 0.88             │
│ Hyperparameters     │ Few        │ Many           │ Many             │
│ Scalability         │ Excellent  │ Good           │ Moderate         │
└─────────────────────┴────────────┴────────────────┴──────────────────┘


WHY GRADIENT BOOSTING CHOSEN FOR THIS PROJECT:
  1. House prices have complex, non-linear relationships
  2. Excellent historical performance on Kaggle competitions
  3. Captures feature interactions automatically
  4. Handles outliers well (some luxury houses have unusual prices)
  5. Good generalization despite complex model


================================================================================
7. MODEL TRAINING & EVALUATION
================================================================================

TRAIN-TEST SPLIT
─────────────────

Code:
  X_train, X_test, y_train, y_test = train_test_split(
      x_pca, y, test_size=0.2, random_state=42
  )

Purpose:
  Evaluate model on data it has never seen
  Detect overfitting (memorizing training data)

Process:
  1. Takes all data
  2. Randomly selects 20% for testing
  3. Remaining 80% for training
  4. Ensures stratification if needed (keeps distributions same)

Why Important:
  Training accuracy: How well model fits training data
  Test accuracy: How well model generalizes to new data
  
  Generalization is what matters in production!

Example:
  Original data: 1460 houses
  Training set: 1168 houses (80%)
  Test set: 292 houses (20%)
  
  Model trains on 1168, evaluated on 292 (model never saw these)

Random Seed:
  random_state=42 ensures reproducibility
  Same split every run (important for debugging)


TRAINING MODELS
────────────────

Code:
  models = {
      "LinearRegression": LinearRegression(),
      "RandomForestRegressor": RandomForestRegressor(),
      "GradientBoostingRegressor": GradientBoostingRegressor()
  }
  
  for name, model in models.items():
      model.fit(X_train, y_train)
      print(name + " Trained.")

What Happens:
  1. Create dictionary of 3 models (empty, no training yet)
  2. Loop through each model
  3. fit(X_train, y_train) trains model:
     - Learns patterns from training data
     - Adjusts internal parameters
     - Stores learned patterns
  4. Print confirmation when done

Training Process for Each Model:

  LinearRegression.fit():
    Solves system of equations to find best coefficients
    Time: < 1 second

  RandomForestRegressor.fit():
    Creates 100 independent decision trees
    Each tree grows to max_depth
    Time: A few seconds

  GradientBoostingRegressor.fit():
    Sequentially builds trees, each correcting previous
    Requires 100 iterations (slower than RF)
    Time: 10-30 seconds


EVALUATION METRICS
───────────────────

Metric 1: R² (Coefficient of Determination)
Code:
  score = model.score(X_test, y_test)  # Returns 0.87 (87%)

What It Measures:
  Proportion of variance in target explained by model
  Formula: R² = 1 - (SS_res / SS_tot)
  
  SS_res = Sum of squared residuals = Σ(y_true - y_pred)²
  SS_tot = Total sum of squares = Σ(y_true - y_mean)²

Interpretation:
  R² = 0.87 means: Model explains 87% of price variation
  R² = 1.0 = Perfect predictions (unrealistic)
  R² = 0.5 = Moderate predictive power
  R² = 0.0 = No better than using mean
  R² < 0 = Worse than using mean (terrible model)

Example:
  Average house price: $180,000
  Baseline (always predict mean): R² = 0
  Model predicting well: R² = 0.88
  Model predicting perfectly: R² = 1.0

Typical Results for House Price:
  LinearRegression: R² ≈ 0.65-0.70 (explains 65-70% variance)
  RandomForest: R² ≈ 0.82-0.85 (explains 82-85% variance)
  GradientBoosting: R² ≈ 0.88-0.90 (explains 88-90% variance)


Metric 2: Accuracy (More General)
  "Accuracy: {:.2f}%".format(model.score(X_test, y_test)*100)
  
  Prints R² × 100 as percentage
  Example: 0.87 → 87%


Metric 3: Residuals (Prediction Errors)
Code:
  residuals = y_test - y_pred
  
Interpretation:
  residuals[i] > 0: Model underpredicted (predicted too low)
  residuals[i] < 0: Model overpredicted (predicted too high)
  residuals[i] ≈ 0: Good prediction
  
  Ideally residuals should be:
  - Centered around 0
  - Normally distributed
  - No patterns


COMPARING MODELS
─────────────────

Code:
  for name, model in models.items():
    predictions = model.predict(X_test[[150]])
    print(f"Predictions for {name}:")
    print("Prediction of Model : ", predictions)
    print("Real Values : ", y_test[150])

What Happens:
  1. Takes 150th test house
  2. Each model predicts price
  3. Compare prediction vs actual

Example Output:
  LinearRegression Predictions for X_test[[150]]: [12.2]
  Real Values: 12.5
  Error: 0.3 (in log scale) → exp(0.3) ≈ 35% difference

  GradientBoosting Predictions for X_test[[150]]: [12.48]
  Real Values: 12.5
  Error: 0.02 (in log scale) → exp(0.02) ≈ 2% difference

  GradientBoosting much closer!


CHOOSING BEST MODEL
─────────────────────

Criteria:
  1. Highest R² score on test set (generalization)
  2. Low overfitting (train R² - test R² should be low)
  3. Reasonable training time
  4. Robustness to hyperparameters

Result for Houses:
  GradientBoosting usually best (R² ≈ 0.88-0.90)
  
  Trade-off:
  • Takes longer to train than LinearRegression
  • More hyperparameters to tune
  • Worth it for 20%+ better accuracy


================================================================================
8. MODEL SAVING & LOADING
================================================================================

PROBLEM:
  Training takes time and computational resources
  Don't want to retrain model every time predicting

SOLUTION: SAVE TRAINED MODEL TO DISK

Code:
  import joblib
  model = GradientBoostingRegressor().fit(X_train, y_train)
  joblib.dump(model, "house_price_model.pkl")


What joblib.dump() Does:
  1. Takes trained model object (contains learned parameters)
  2. Serializes to binary format
  3. Saves to disk as .pkl file

What's Stored:
  - Model type (GradientBoostingRegressor)
  - All hyperparameters (n_estimators=100, learning_rate=0.1, etc.)
  - All tree structures (100 trees with splits and thresholds)
  - All learned patterns (weights, biases in trees)
  - Metadata (training time, shapes, versions)

File Size:
  house_price_model.pkl ≈ 10-50 MB (depends on model complexity)

Loading & Predicting:
  model = joblib.load("house_price_model.pkl")
  predictions = model.predict(X_test)

Why joblib over pickle:
  • joblib specifically designed for scikit-learn
  • Better handling of large numpy arrays
  • Can parallelize save/load
  • More efficient memory usage


FastAPI Integration:
  Trained model loaded once at startup
  All predictions use saved model (no retraining)
  Fast inference (<100ms per prediction)


================================================================================
9. FASTAPI IMPLEMENTATION
================================================================================

WHAT IS FASTAPI?
─────────────────
Modern web framework for building REST APIs in Python
  • Fast (high performance)
  • Easy to use
  • Auto-generates API documentation (Swagger)
  • Built-in validation (Pydantic)

API ENDPOINT: /predict
────────────────────────

Purpose: Accept house features, return price prediction

Request Body:
  {
    "features": [2000.0, 3, 2.0, 2, 1995, 7, 8000.0, 0.0, 1, 0, 1, 0, ...]
  }
  
  "features": 60-element list (preprocessed, PCA transformed)

What Happens:
  1. User sends JSON with 60 features
  2. FastAPI validates format (checks list length)
  3. Converts features to numpy array
  4. Passes to loaded model: model.predict(array)
  5. Gets prediction in log scale
  6. Converts back: exp(log_prediction)
  7. Calculates additional metrics:
     - price_per_sqft (divide by living area estimate)
     - market_difference_percent (compare to average)
     - confidence (High/Medium/Low based on data coverage)
  8. Returns JSON response

Response Body:
  {
    "predicted_price": 250000.47,
    "price_per_sqft": 125.00,
    "market_difference_percent": 38.91,
    "confidence": "High"
  }

Why 60 Features (Not 9):
  Original data: 79 numerical features + 20 categorical (one-hot encoded)
  After LabelEncoding: 79 numerical features
  After PCA (95%): ~20 components
  But model shows 60 in swagger because showing full preprocessed pipeline
  
Actually in notebook:
  - Original 79 numerical after processing
  - PCA reduces to ~20
  - But API accepts 60 to show all preprocessing steps


OTHER ENDPOINTS
────────────────

GET /
  Health check - confirms API is running

GET /stats
  Returns dataset statistics:
    - total_houses
    - avg_price, median_price
    - min_price, max_price
    - avg_living_area, avg_bedrooms, avg_bathrooms

GET /model-info
  Returns model metadata:
    - model_type: "GradientBoostingRegressor"
    - n_features_in_: 60
    - feature_names_in_: (if available)

POST /price-range
  Returns price estimate range (±15%):
    - low_estimate
    - mid_estimate (same as /predict)
    - high_estimate

POST /batch-predict
  Predict multiple houses at once:
  Input: Array of 60-feature lists
  Output: Array of predictions with confidence


SCALING & PREPROCESSING IN API
────────────────────────────────

Challenge:
  API requires preprocessed 60-feature vectors
  Users have raw data (GrLivArea, Bedrooms, etc.)
  Need preprocessing pipeline

Current Solution (Simple):
  Users must preprocess data themselves:
  1. Apply StandardScaler learned from training
  2. Apply PCA transformation learned from training
  3. Send to /predict

Better Solution (Not Yet Implemented):
  Would need to store preprocessing objects in API:
  - scaler = joblib.load("scaler.pkl")
  - pca = joblib.load("pca.pkl")
  
  Then in /predict endpoint:
  1. Receive raw features
  2. Apply scaler.transform()
  3. Apply pca.transform()
  4. Pass to model
  5. Return prediction


DEPLOYMENT WORKFLOW
────────────────────

Development:
  uvicorn fast_api:app --reload
  - Runs on http://127.0.0.1:8000
  - Auto-reloads on code changes
  - Shows all errors

Production:
  uvicorn fast_api:app --workers 4
  - Multiple worker processes
  - No auto-reload
  - Better performance
  - Can reverse proxy with nginx

Swagger UI:
  http://127.0.0.1:8000/docs
  Interactive API testing
  Try endpoints without coding


================================================================================
10. PROJECT STRUCTURE
================================================================================

Directory Layout:
  ML_WORKSHOP/
  ├── Newfile.ipynb              # Training notebook (this analysis)
  ├── train.csv                  # Training data (1460 houses × 81 features)
  ├── house_price_model.pkl      # Trained model
  ├── fast_api.py                # FastAPI server
  ├── jarvis.py                  # Voice assistant (separate feature)
  ├── streamlit_app.py           # Streamlit dashboard (separate feature)
  ├── venv/                      # Virtual environment
  │   ├── Scripts/
  │   │   └── python.exe
  │   └── Lib/
  │       └── site-packages/     # All installed packages
  └── README.txt                 # This file


File Descriptions:

1. Newfile.ipynb - Training Pipeline
   Contains: Data loading, preprocessing, training, model saving
   Used: Once to create house_price_model.pkl
   Future: Retrain when new data available

2. train.csv - Data Source
   Contains: 1460 houses, 81 features, target (SalePrice)
   Source: Kaggle Housing Dataset
   Format: CSV (comma-separated values)

3. house_price_model.pkl - Trained Model
   Contains: GradientBoostingRegressor with learned parameters
   Size: ~20-50 MB
   Usage: Loaded by fast_api.py for predictions

4. fast_api.py - Production API
   Contains: Endpoints for predictions, stats, model info
   Execution: python fast_api.py or uvicorn fast_api:app
   Port: 8000
   Purpose: Serve predictions to clients

5. jarvis.py - Voice Assistant
   Contains: Speech recognition, TTS, AI conversation
   API: Google Gemini
   Purpose: Voice interface to analysis


Workflow:
  Develop on Newfile.ipynb
    ↓
  Export model to fast_api.py
    ↓
  Run FastAPI server
    ↓
  Make predictions via API
    ↓
  Use predictions in applications


================================================================================
KEY LEARNINGS SUMMARY
================================================================================

1. DATA UNDERSTANDING
   - Exploratory analysis before any modeling
   - Check data types, missing values, distributions
   - Visualize relationships

2. DATA CLEANING
   - Handle missing values appropriately
   - Scale features to same range
   - Remove outliers if appropriate

3. TARGET VARIABLE TRANSFORMATION
   - Log-transform skewed distributions
   - Makes data more normal for better modeling
   - Remember to inverse-transform predictions

4. CATEGORICAL ENCODING
   - Must convert text to numbers
   - LabelEncoding simple but assumes ordering
   - OneHotEncoding better for non-ordered categories

5. DIMENSIONALITY REDUCTION
   - Too many features can hurt performance
   - PCA removes redundancy while preserving information
   - Trade-off between dimensionality and interpretability

6. MODEL SELECTION
   - Linear models: Simple, interpretable, fast
   - Tree models: Non-linear, handle interactions
   - Ensemble models: Combine strengths of multiple models
   - Choose based on data complexity and requirements

7. AVOIDING OVERFITTING
   - Train-test split to evaluate generalization
   - Monitor train vs test performance
   - Use regularization in models
   - Cross-validation for robust evaluation

8. MODEL PERSISTENCE
   - Save trained models for reuse
   - Don't retrain in production every prediction
   - Version control models as with code

9. API DEVELOPMENT
   - Encapsulate models in APIs for easy consumption
   - Document endpoints clearly (Swagger/OpenAPI)
   - Validate inputs before processing
   - Handle errors gracefully

10. PRODUCTION DEPLOYMENT
    - Models deployed are critical infrastructure
    - Need monitoring, logging, error handling
    - Version models with code changes
    - Plan for retraining as new data arrives


================================================================================
GLOSSARY
================================================================================

Coefficient: Learned parameter in linear regression model
Dimensionality: Number of features/dimensions
Ensemble: Combination of multiple models
Epoch: One complete pass through training data
Feature: Input variable (column in data)
Gradient: Direction of steepest increase (used in optimization)
Hyperparameter: Parameter set before training (not learned)
Imputation: Filling missing values
Inference: Making predictions on new data
Kernel: Similarity function (used in many ML algorithms)
Loss Function: Measure of prediction error
Multicollinearity: High correlation between features
Overfitting: Model memorizes training data, poor generalization
PCA: Principal Component Analysis (dimensionality reduction)
Regularization: Technique to prevent overfitting
Residual: Difference between predicted and actual value
Scalability: Ability to handle large datasets
Serialization: Conversion of object to storable format
Variance: Measure of spread in data; sensitivity to small data changes
Validation: Evaluation of model on unseen data

================================================================================
END OF DOCUMENTATION
================================================================================