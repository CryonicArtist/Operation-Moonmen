# 1. Load data and construct response vector y and design matrix Z
wells <- read.table(file = url("https://michaeljauch.github.io/STA4102Data/wells.txt"), 
                    sep = " ", header = TRUE)
n <- nrow(wells)
y <- wells[, c("switch")]
ones <- rep(1, n)
Z <- as.matrix(cbind(ones, wells[, c("arsenic", "dist", "assoc", "educ")]))

# 2. Define the negative log-likelihood function for MLE
# Minimizing the negative log-likelihood is equivalent to maximizing the log-likelihood
neg_loglik <- function(beta, Z, y) {
  eta <- as.vector(Z %*% beta)
  # Use numerically stable log(1 + exp(eta)) = -plogis(eta, lower.tail = FALSE, log.p = TRUE)
  log_1_plus_exp_eta <- ifelse(eta > 0, eta + log1p(exp(-eta)), log1p(exp(eta)))
  ll <- sum(y * eta - log_1_plus_exp_eta)
  return(-ll)
}

# Analytical gradient of the negative log-likelihood (speeds up optimization)
neg_grad <- function(beta, Z, y) {
  eta <- as.vector(Z %*% beta)
  pi_hat <- 1 / (1 + exp(-eta))
  return(-as.vector(t(Z) %*% (y - pi_hat)))
}

# 3. Perform Maximum Likelihood Estimation using optim() (BFGS quasi-Newton)
beta_init <- rep(0, ncol(Z))
mle_fit <- optim(par = beta_init,
                 fn = neg_loglik,
                 gr = neg_grad,
                 Z = Z,
                 y = y,
                 method = "BFGS",
                 hessian = TRUE)

# Extract MLE parameter estimates
beta_hat <- mle_fit$par
names(beta_hat) <- c("(Intercept)", "arsenic", "dist", "assoc", "educ")

# 4. Compute Standard Errors, z-values, and p-values from Observed Fisher Information
# At the MLE, the Hessian of the negative log-likelihood equals Z^T W Z
cov_matrix <- solve(mle_fit$hessian)
se_beta <- sqrt(diag(cov_matrix))
z_values <- beta_hat / se_beta
p_values <- 2 * pnorm(-abs(z_values))

# Combine into a clean summary table
mle_summary <- data.frame(
  Estimate   = beta_hat,
  Std.Error  = se_beta,
  z.value    = z_values,
  p.value    = p_values
)

cat("=== Custom MLE Logistic Regression Results ===\n")
print(round(mle_summary, 5))
cat("\nMaximized Log-Likelihood:", -mle_fit$value, "\n\n")

# 5. Verify results against R's built-in glm() function
glm_fit <- glm(switch ~ arsenic + dist + assoc + educ, 
               data = wells, 
               family = binomial(link = "logit"))

cat("=== Verification via glm() ===\n")
print(round(coef(summary(glm_fit)), 5))