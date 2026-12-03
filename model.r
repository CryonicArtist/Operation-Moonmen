# 1. Load data and construct response vector y and design matrix Z
wells <- read.table(file = url("https://michaeljauch.github.io/STA4102Data/wells.txt"), 
                    sep = " ", header = TRUE)
n <- nrow(wells)
y <- wells[, c("switch")]
ones <- rep(1, n)
Z <- as.matrix(cbind(ones, wells[, c("arsenic", "dist", "assoc", "educ")]))

# 2. Define the negative log-likelihood and analytical gradient
neg_loglik <- function(beta, Z, y) {
  eta <- as.vector(Z %*% beta)
  log_1_plus_exp_eta <- ifelse(eta > 0, eta + log1p(exp(-eta)), log1p(exp(eta)))
  return(-sum(y * eta - log_1_plus_exp_eta))
}

neg_grad <- function(beta, Z, y) {
  eta <- as.vector(Z %*% beta)
  pi_hat <- 1 / (1 + exp(-eta))
  return(-as.vector(t(Z) %*% (y - pi_hat)))
}

# 3. Perform Maximum Likelihood Estimation using optim()
beta_init <- rep(0, ncol(Z))
mle_fit <- optim(par = beta_init,
                 fn = neg_loglik,
                 gr = neg_grad,
                 Z = Z,
                 y = y,
                 method = "BFGS",
                 hessian = TRUE)

# Extract MLE estimates and standard errors
beta_hat <- mle_fit$par
names(beta_hat) <- c("(Intercept)", "arsenic", "dist", "assoc", "educ")
cov_matrix <- solve(mle_fit$hessian)
se_beta <- sqrt(diag(cov_matrix))
z_values <- beta_hat / se_beta
p_values <- 2 * pnorm(-abs(z_values))

mle_summary <- data.frame(
  Estimate  = beta_hat,
  Std.Error = se_beta,
  z.value   = z_values,
  p.value   = p_values
)

cat("=== Custom MLE Logistic Regression Results ===\n")
print(round(mle_summary, 5))

# 4. Visualize the Fitted Logistic Regression Model
# Set up a 1x2 side-by-side plotting layout
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 3, 1.5))

# --- PANEL 1: Predicted Switching Probability vs. Distance & Arsenic ---
dist_grid <- seq(min(wells$dist), max(wells$dist), length.out = 200)
mean_assoc <- mean(wells$assoc)
mean_educ  <- mean(wells$educ)

# Helper function to compute predicted probabilities from beta_hat
predict_prob <- function(arsenic_val, dist_vec) {
  Z_new <- cbind(1, arsenic_val, dist_vec, mean_assoc, mean_educ)
  eta <- as.vector(Z_new %*% beta_hat)
  return(1 / (1 + exp(-eta)))
}

# Plot observed data (jittered vertically for visibility)
plot(wells$dist, jitter(wells$switch, amount = 0.03),
     pch = 16, cex = 0.4, col = rgb(0.2, 0.2, 0.2, 0.2),
     xlab = "Distance to Nearest Safe Well (meters)",
     ylab = "Probability of Switching Wells",
     main = "Predicted Switching Probability",
     ylim = c(-0.05, 1.05))

# Overlay logistic curves for 3 representative arsenic levels
arsenic_levels <- c(0.6, 1.5, 3.0)
colors <- c("#1b9e77", "#d95f02", "#7570b3")

for (i in seq_along(arsenic_levels)) {
  lines(dist_grid, predict_prob(arsenic_levels[i], dist_grid),
        col = colors[i], lwd = 2.5)
}

legend("topright",
       legend = paste("Arsenic =", arsenic_levels),
       col = colors, lwd = 2.5, bty = "n", cex = 0.85)

# --- PANEL 2: Standardized Log-Odds Effects (95% Confidence Intervals) ---
# Standardize predictors (excluding intercept) so magnitudes are directly comparable
sd_predictors <- apply(Z[, -1], 2, sd)
std_est <- beta_hat[-1] * sd_predictors
std_se  <- se_beta[-1] * sd_predictors
ci_low  <- std_est - 1.96 * std_se
ci_high <- std_est + 1.96 * std_se

pred_labels <- c("Arsenic\n(+1 SD)", "Distance\n(+1 SD)", 
                 "Community Assoc.\n(+1 SD)", "Education\n(+1 SD)")
y_pos <- length(std_est):1

plot(std_est, y_pos,
     xlim = range(c(ci_low, ci_high, 0)) * 1.15,
     ylim = c(0.5, length(std_est) + 0.5),
     pch = 19, cex = 1.3, col = "#2b5c8f",
     yaxt = "n",
     xlab = "Change in Log-Odds (per 1 SD increase)",
     ylab = "",
     main = "Standardized Predictor Effects (95% CI)")

axis(2, at = y_pos, labels = pred_labels, las = 1, cex.axis = 0.85)
abline(v = 0, lty = 2, col = "firebrick", lwd = 1.5)
segments(ci_low, y_pos, ci_high, y_pos, col = "#2b5c8f", lwd = 2)

# Reset plotting layout
par(mfrow = c(1, 1))