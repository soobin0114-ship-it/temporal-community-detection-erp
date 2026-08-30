#!/usr/bin/env Rscript

PROJECT_ROOT <- normalizePath(".", winslash = "/", mustWork = TRUE)
PHASE2_ROOT <- file.path("03_experiments", "phase2_method_comparison_v4")
METHOD_ROOT <- Sys.getenv(
  "DSBM_METHOD_ROOT",
  unset = file.path("03_experiments", "phase2_dsbm_binary_stability")
)
CONFIG_DIR <- file.path(METHOD_ROOT, "configs")
RESULT_DIR <- file.path(METHOD_ROOT, "task_results")
PER_Q_DIR <- file.path(METHOD_ROOT, "per_q")
MEMBERSHIP_DIR <- file.path(METHOD_ROOT, "memberships")
TRANSITION_DIR <- file.path(METHOD_ROOT, "transition_matrices")
Q_TASK_RESULT_DIR <- file.path(METHOD_ROOT, "q_task_results")
Q_MEMBERSHIP_DIR <- file.path(METHOD_ROOT, "q_memberships")
Q_TRANSITION_DIR <- file.path(METHOD_ROOT, "q_transition_matrices")
TABLE_DIR <- file.path(METHOD_ROOT, "tables")
REPORT_DIR <- file.path(METHOD_ROOT, "reports")

N_NODES <- as.integer(Sys.getenv("DSBM_N_NODES", unset = "1000"))
T_WEEKS <- as.integer(Sys.getenv("DSBM_T_WEEKS", unset = "30"))
QMIN <- 2L
QMAX <- 12L
# Defaults are used only by the legacy prepare commands in this file.
# Stage-specific manifests, including the D3-locked full calibration, carry
# explicit nstart/external_run_id values and override these constants.
NSTART_DEFAULT <- 25L
PERTURBATION_RATE <- 0.2
ITER_MAX <- 50L
EXTERNAL_RUNS <- 5L
TASK_PATH <- Sys.getenv(
  "DSBM_TASK_PATH",
  unset = file.path(CONFIG_DIR, "dsbm_binary_stability_tasks.csv")
)
Q_TASK_PATH <- Sys.getenv(
  "DSBM_Q_TASK_PATH",
  unset = file.path(CONFIG_DIR, "dsbm_binary_stability_q_tasks.csv")
)

args <- commandArgs(trailingOnly = TRUE)
RNGkind("L'Ecuyer-CMRG")

die <- function(...) {
  stop(paste(..., collapse = ""), call. = FALSE)
}

json_scalar <- function(x) {
  if (is.logical(x)) return(ifelse(isTRUE(x), "true", "false"))
  if (is.numeric(x)) return(as.character(x))
  paste0('"', gsub('"', '\\"', as.character(x), fixed = TRUE), '"')
}

print_json <- function(items) {
  keys <- names(items)
  lines <- vapply(seq_along(items), function(i) {
    comma <- if (i < length(items)) "," else ""
    paste0('  "', keys[[i]], '": ', json_scalar(items[[i]]), comma)
  }, character(1))
  cat("{\n", paste(lines, collapse = "\n"), "\n}\n", sep = "")
}

ensure_dirs <- function() {
  for (p in c(CONFIG_DIR, RESULT_DIR, PER_Q_DIR, MEMBERSHIP_DIR, TRANSITION_DIR, Q_TASK_RESULT_DIR, Q_MEMBERSHIP_DIR, Q_TRANSITION_DIR, TABLE_DIR, REPORT_DIR)) {
    dir.create(p, recursive = TRUE, showWarnings = FALSE)
  }
}

read_csv_simple <- function(path) {
  if (!file.exists(path)) die("Missing file: ", path)
  utils::read.csv(path, stringsAsFactors = FALSE, check.names = FALSE)
}

git_commit <- function() {
  from_env <- Sys.getenv("PROJECT_GIT_COMMIT", unset = "")
  if (nzchar(from_env)) return(from_env)
  out <- tryCatch(system("git rev-parse HEAD", intern = TRUE, ignore.stderr = TRUE), error = function(e) character())
  if (length(out) == 1L && nzchar(out[[1]])) out[[1]] else "UNAVAILABLE"
}

rng_descriptor <- function() {
  paste(RNGkind(), collapse = ";")
}

condition_order <- function(condition_ids) {
  wanted <- c(
    "easy-sparse", "easy-mod", "easy-dense",
    "mid-sparse", "mid-mod", "mid-dense",
    "hard-sparse", "hard-mod", "hard-dense"
  )
  missing <- setdiff(unique(condition_ids), wanted)
  if (length(missing) > 0L) die("Unexpected condition_id values: ", paste(missing, collapse = ", "))
  wanted
}

prepare_tasks <- function() {
  ensure_dirs()
  manifest_path <- file.path(PHASE2_ROOT, "data", "scenario_manifest_v4.csv")
  manifest <- read_csv_simple(manifest_path)
  manifest <- manifest[manifest$status == "PASS" & manifest$split == "calibrate" & manifest$seed_num == 7L, ]
  if (nrow(manifest) != 9L) die("Expected 9 seed007 calibration scenarios, found ", nrow(manifest))

  cond_order <- condition_order(manifest$condition_id)
  manifest$condition_index <- match(manifest$condition_id, cond_order)
  manifest <- manifest[order(manifest$condition_index), ]

  tasks <- manifest[rep(seq_len(nrow(manifest)), each = EXTERNAL_RUNS), ]
  tasks$external_run_id <- rep(seq_len(EXTERNAL_RUNS), times = nrow(manifest))
  tasks$task_index <- seq_len(nrow(tasks))
  tasks$representation <- "binary"
  tasks$method <- "dsbm"
  tasks$method_variant <- "dsbm_icl"
  tasks$calibration_stage <- "stability_pilot"
  tasks$Qmin <- QMIN
  tasks$Qmax <- QMAX
  tasks$nstart <- NSTART_DEFAULT
  tasks$perturbation_rate <- PERTURBATION_RATE
  tasks$iter_max <- ITER_MAX
  tasks$nb_cores <- 4L
  tasks$fit_seed <- 100000L + tasks$condition_index * 10000L + tasks$seed_num * 100L + tasks$external_run_id
  tasks$input_graph_dir <- file.path("01_data", "synthetic", "case2", tasks$split, "graphs")
  tasks$output_dir <- METHOD_ROOT

  keep <- c(
    "task_index", "scenario_id", "condition_id", "condition_index", "split", "mu", "sparsity",
    "seed", "seed_num", "representation", "method", "method_variant", "calibration_stage",
    "external_run_id", "fit_seed", "Qmin", "Qmax", "nstart", "perturbation_rate",
    "iter_max", "nb_cores", "input_graph_dir", "output_dir"
  )
  utils::write.csv(tasks[, keep], TASK_PATH, row.names = FALSE)
  print_json(list(status = "PASS", task_path = normalizePath(TASK_PATH, winslash = "/", mustWork = FALSE), n_tasks = nrow(tasks)))
}

prepare_q_tasks <- function() {
  ensure_dirs()
  manifest_path <- file.path(PHASE2_ROOT, "data", "scenario_manifest_v4.csv")
  manifest <- read_csv_simple(manifest_path)
  manifest <- manifest[manifest$status == "PASS" & manifest$split == "calibrate" & manifest$seed_num == 7L, ]
  if (nrow(manifest) != 9L) die("Expected 9 seed007 calibration scenarios, found ", nrow(manifest))

  cond_order <- condition_order(manifest$condition_id)
  manifest$condition_index <- match(manifest$condition_id, cond_order)
  manifest <- manifest[order(manifest$condition_index), ]

  base <- manifest[rep(seq_len(nrow(manifest)), each = EXTERNAL_RUNS), ]
  base$external_run_id <- rep(seq_len(EXTERNAL_RUNS), times = nrow(manifest))
  base$repeat_task_index <- seq_len(nrow(base))
  base$base_fit_seed <- 100000L + base$condition_index * 10000L + base$seed_num * 100L + base$external_run_id

  q_values <- QMIN:QMAX
  tasks <- base[rep(seq_len(nrow(base)), each = length(q_values)), ]
  tasks$Q <- rep(q_values, times = nrow(base))
  tasks$fit_seed <- tasks$base_fit_seed * 100L + tasks$Q
  tasks$task_index <- seq_len(nrow(tasks))
  tasks$representation <- "binary"
  tasks$method <- "dsbm"
  tasks$method_variant <- "dsbm_icl"
  tasks$calibration_stage <- "stability_pilot_q_task"
  tasks$Qmin <- tasks$Q
  tasks$Qmax <- tasks$Q
  tasks$nstart <- NSTART_DEFAULT
  tasks$perturbation_rate <- PERTURBATION_RATE
  tasks$iter_max <- ITER_MAX
  tasks$nb_cores <- 4L
  tasks$input_graph_dir <- file.path("01_data", "synthetic", "case2", tasks$split, "graphs")
  tasks$output_dir <- METHOD_ROOT

  keep <- c(
    "task_index", "repeat_task_index", "scenario_id", "condition_id", "condition_index",
    "split", "mu", "sparsity", "seed", "seed_num", "representation", "method",
    "method_variant", "calibration_stage", "external_run_id", "base_fit_seed", "fit_seed", "Q",
    "Qmin", "Qmax", "nstart", "perturbation_rate", "iter_max", "nb_cores",
    "input_graph_dir", "output_dir"
  )
  utils::write.csv(tasks[, keep], Q_TASK_PATH, row.names = FALSE)
  print_json(list(
    status = "PASS",
    task_path = normalizePath(Q_TASK_PATH, winslash = "/", mustWork = FALSE),
    n_tasks = nrow(tasks),
    n_repeats = nrow(base),
    q_values = paste(q_values, collapse = ",")
  ))
}

parse_run_args <- function(argv) {
  out <- list(
    task_index = NA_integer_,
    nb_cores = 4L,
    qmin = NA_integer_,
    qmax = NA_integer_,
    nstart = NA_integer_,
    iter_max = NA_integer_
  )
  i <- 2L
  while (i <= length(argv)) {
    key <- argv[[i]]
    if (key == "--task-index") {
      out$task_index <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else if (key == "--nb-cores") {
      out$nb_cores <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else if (key == "--qmin") {
      out$qmin <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else if (key == "--qmax") {
      out$qmax <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else if (key == "--nstart") {
      out$nstart <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else if (key == "--iter-max") {
      out$iter_max <- as.integer(argv[[i + 1L]])
      i <- i + 2L
    } else {
      die("Unknown run-task argument: ", key)
    }
  }
  if (is.na(out$task_index)) die("--task-index is required")
  out
}

apply_fit_overrides <- function(row, opts) {
  if (!is.na(opts$qmin)) row$Qmin <- opts$qmin
  if (!is.na(opts$qmax)) row$Qmax <- opts$qmax
  if (!is.na(opts$nstart)) row$nstart <- opts$nstart
  if (!is.na(opts$iter_max)) row$iter_max <- opts$iter_max
  if (as.integer(row$Qmin) > as.integer(row$Qmax)) die("Qmin cannot exceed Qmax")
  row
}

load_edges_as_array <- function(scenario_id, split, task_index = NA_integer_, input_graph_dir = "", representation = "binary") {
  representation <- tolower(as.character(representation))
  if (!(representation %in% c("binary", "weighted"))) {
    die("Unsupported representation: ", representation)
  }
  Y <- array(0, dim = c(T_WEEKS, N_NODES, N_NODES))
  graph_dir <- if (!is.null(input_graph_dir) && length(input_graph_dir) == 1L && nzchar(input_graph_dir)) {
    input_graph_dir
  } else {
    file.path("01_data", "synthetic", "case2", split, "graphs")
  }
  checksum_rows <- data.frame()
  for (week in 0:(T_WEEKS - 1L)) {
    path <- file.path(graph_dir, sprintf("%s_week%02d_edges.csv", scenario_id, week))
    edges <- read_csv_simple(path)
    needed <- c("source", "target")
    if (representation == "weighted") needed <- c(needed, "weight")
    if (!all(needed %in% names(edges))) die("Missing source/target columns in ", path)
    source <- as.integer(edges$source) + 1L
    target <- as.integer(edges$target) + 1L
    if (length(source) == 0L) die("Empty edge file: ", path)
    if (min(source, target) < 1L || max(source, target) > N_NODES) die("Node id out of range in ", path)
    if (any(source == target)) die("Self-loop found in ", path)
    pair_key <- paste(pmin(source, target), pmax(source, target), sep = ":")
    if (anyDuplicated(pair_key)) die("Duplicate undirected edge found in ", path)
    edge_value <- if (representation == "weighted") as.numeric(edges$weight) else rep(1, length(source))
    if (any(!is.finite(edge_value)) || any(edge_value <= 0)) die("Non-finite or non-positive edge value in ", path)
    week_matrix <- Y[week + 1L, , ]
    week_matrix[cbind(source, target)] <- edge_value
    week_matrix[cbind(target, source)] <- edge_value
    Y[week + 1L, , ] <- week_matrix
    checksum_rows <- rbind(checksum_rows, data.frame(
      task_index = task_index,
      scenario_id = scenario_id,
      representation = representation,
      week = week,
      edge_path = path,
      edge_md5 = unname(tools::md5sum(path)),
      n_edges = length(source),
      min_positive_edge_value = min(edge_value),
      median_positive_edge_value = stats::median(edge_value),
      max_positive_edge_value = max(edge_value),
      stringsAsFactors = FALSE
    ))
  }
  list(Y = Y, input_checksums = checksum_rows)
}

extract_models <- function(fit_obj) {
  if (is.list(fit_obj) && length(fit_obj) >= 1L && all(vapply(fit_obj, function(x) is.list(x) && "membership" %in% names(x), logical(1)))) {
    return(fit_obj)
  }
  if (is.list(fit_obj) && "models" %in% names(fit_obj)) {
    return(fit_obj$models)
  }
  if (is.list(fit_obj) && "membership" %in% names(fit_obj)) {
    return(list(fit_obj))
  }
  die("Cannot locate dynsbm model list in select.dynsbm return object")
}

model_transition <- function(model) {
  if ("trans" %in% names(model)) return(model$trans)
  if ("transition" %in% names(model)) return(model$transition)
  NULL
}

model_iter <- function(model) {
  candidates <- c("iter", "iterations", "nb.iter", "niter")
  for (nm in candidates) {
    if (nm %in% names(model)) return(as.integer(model[[nm]][1]))
  }
  NA_integer_
}

validate_model <- function(model, q) {
  membership <- model$membership
  transition <- model_transition(model)
  ok_membership <- identical(dim(membership), c(N_NODES, T_WEEKS)) && all(is.finite(membership)) && min(membership) >= 1
  ok_transition <- !is.null(transition) && identical(dim(transition), c(q, q)) && all(is.finite(transition))
  row_sum_ok <- FALSE
  col_sum_ok <- FALSE
  row_sum_max_abs_error <- NA_real_
  col_sum_max_abs_error <- NA_real_
  stochastic_axis <- "none"
  if (ok_transition) {
    row_sum_max_abs_error <- max(abs(rowSums(transition) - 1))
    col_sum_max_abs_error <- max(abs(colSums(transition) - 1))
    row_sum_ok <- row_sum_max_abs_error < 1e-2
    col_sum_ok <- col_sum_max_abs_error < 1e-4
    stochastic_axis <- if (row_sum_ok && col_sum_ok) {
      "row_and_column"
    } else if (row_sum_ok) {
      "row"
    } else if (col_sum_ok) {
      "column"
    } else {
      "none"
    }
  }
  list(
    ok = ok_membership && ok_transition && (row_sum_ok || col_sum_ok),
    row_sum_ok = row_sum_ok,
    col_sum_ok = col_sum_ok,
    row_sum_max_abs_error = row_sum_max_abs_error,
    col_sum_max_abs_error = col_sum_max_abs_error,
    stochastic_axis = stochastic_axis
  )
}

write_membership <- function(path, membership) {
  df <- data.frame(node_id = 0:(nrow(membership) - 1L), membership, check.names = FALSE)
  names(df) <- c("node_id", sprintf("week_%02d", 0:(ncol(membership) - 1L)))
  utils::write.csv(df, gzfile(path), row.names = FALSE)
}

fit_once <- function(row, nb_cores, write_transitions = TRUE) {
  start_time <- Sys.time()
  input_graph_dir <- if ("input_graph_dir" %in% names(row)) row$input_graph_dir[[1]] else ""
  representation <- if ("representation" %in% names(row)) tolower(as.character(row$representation[[1]])) else "binary"
  if (!(representation %in% c("binary", "weighted"))) die("Unsupported representation: ", representation)
  edge_type <- if (representation == "weighted") "continuous" else "binary"
  loaded <- load_edges_as_array(
    row$scenario_id,
    row$split,
    row$task_index,
    input_graph_dir,
    representation
  )
  Y <- loaded$Y
  present <- matrix(1L, nrow = N_NODES, ncol = T_WEEKS)
  input_ok <- identical(dim(Y), c(T_WEEKS, N_NODES, N_NODES)) && identical(dim(present), c(N_NODES, T_WEEKS))
  if (!input_ok) die("Input shape validation failed for ", row$scenario_id)

  set.seed(as.integer(row$fit_seed))
  fit <- dynsbm::select.dynsbm(
    Y = Y,
    present = present,
    Qmin = as.integer(row$Qmin),
    Qmax = as.integer(row$Qmax),
    edge.type = edge_type,
    directed = FALSE,
    self.loop = FALSE,
    fixed.param = FALSE,
    nb.cores = nb_cores,
    iter.max = as.integer(row$iter_max),
    nstart = as.integer(row$nstart),
    perturbation.rate = as.numeric(row$perturbation_rate),
    plot = FALSE
  )
  models <- extract_models(fit)
  expected_len <- as.integer(row$Qmax - row$Qmin + 1L)
  if (length(models) != expected_len) die("Expected ", expected_len, " models, found ", length(models))

  compute_icl <- getFromNamespace("compute.icl", "dynsbm")
  per_q <- data.frame()
  for (idx in seq_along(models)) {
    q <- as.integer(row$Qmin + idx - 1L)
    model <- models[[idx]]
    transition <- model_transition(model)
    iter <- model_iter(model)
    validation <- validate_model(model, q)
    icl <- as.numeric(compute_icl(model))
    loglik <- if ("loglikelihood" %in% names(model)) as.numeric(model$loglikelihood) else NA_real_
    non_empty <- length(unique(as.vector(model$membership)))
    max_iter_reached <- !is.na(iter) && iter >= as.integer(row$iter_max)
    per_q <- rbind(per_q, data.frame(
      task_index = row$task_index,
      scenario_id = row$scenario_id,
      condition_id = row$condition_id,
      condition_index = row$condition_index,
      seed_num = row$seed_num,
      external_run_id = row$external_run_id,
      fit_seed = row$fit_seed,
      Q = q,
      ICL = icl,
      loglikelihood = loglik,
      iter = iter,
      max_iter_reached = max_iter_reached,
      non_empty_groups = non_empty,
      transition_row_sum_ok = validation$row_sum_ok,
      transition_col_sum_ok = validation$col_sum_ok,
      transition_row_sum_max_abs_error = validation$row_sum_max_abs_error,
      transition_col_sum_max_abs_error = validation$col_sum_max_abs_error,
      transition_stochastic_axis = validation$stochastic_axis,
      validation_status = if (validation$ok) "PASS" else "FAIL",
      stringsAsFactors = FALSE
    ))
    if (isTRUE(write_transitions)) {
      trans_path <- file.path(TRANSITION_DIR, sprintf("task_%04d_Q%02d_transition.csv", row$task_index, q))
      utils::write.csv(transition, trans_path, row.names = FALSE)
    }
  }

  finite_icl <- is.finite(per_q$ICL)
  if (!all(finite_icl)) die("Non-finite ICL for task ", row$task_index)
  best_icl <- max(per_q$ICL)
  selected_q <- min(per_q$Q[abs(per_q$ICL - best_icl) <= 1e-8])
  per_q$selected_by_icl <- per_q$Q == selected_q
  selected_idx <- selected_q - as.integer(row$Qmin) + 1L
  selected_model <- models[[selected_idx]]
  selected_validation <- validate_model(selected_model, selected_q)
  elapsed_sec <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
  list(
    per_q = per_q,
    selected_q = selected_q,
    selected_model = selected_model,
    selected_validation = selected_validation,
    representation = representation,
    edge_type = edge_type,
    elapsed_sec = elapsed_sec,
    input_checksums = loaded$input_checksums
  )
}

run_task <- function() {
  ensure_dirs()
  if (!requireNamespace("dynsbm", quietly = TRUE)) die("dynsbm package is not available")
  library(dynsbm)

  opts <- parse_run_args(args)
  tasks <- read_csv_simple(TASK_PATH)
  row <- tasks[tasks$task_index == opts$task_index, ]
  if (nrow(row) != 1L) die("Expected exactly one task for task_index=", opts$task_index)
  row <- apply_fit_overrides(row, opts)

  fit_result <- fit_once(row, opts$nb_cores, write_transitions = TRUE)
  per_q <- fit_result$per_q
  selected_q <- fit_result$selected_q
  selected_model <- fit_result$selected_model

  membership_path <- file.path(MEMBERSHIP_DIR, sprintf("task_%04d_selected_membership.csv.gz", row$task_index))
  write_membership(membership_path, selected_model$membership)
  per_q_path <- file.path(PER_Q_DIR, sprintf("task_%04d_per_q.csv", row$task_index))
  utils::write.csv(per_q, per_q_path, row.names = FALSE)
  checksum_path <- file.path(TABLE_DIR, sprintf("task_%04d_input_checksums.csv", row$task_index))
  utils::write.csv(fit_result$input_checksums, checksum_path, row.names = FALSE)

  selected_row <- per_q[per_q$Q == selected_q, ]
  selected_pass <- all(per_q$validation_status == "PASS") && isTRUE(fit_result$selected_validation$ok)
  summary <- data.frame(
    task_index = row$task_index,
    scenario_id = row$scenario_id,
    condition_id = row$condition_id,
    condition_index = row$condition_index,
    split = row$split,
    mu = row$mu,
    sparsity = row$sparsity,
    seed = row$seed,
    seed_num = row$seed_num,
    representation = fit_result$representation,
    edge_type = fit_result$edge_type,
    external_run_id = row$external_run_id,
    fit_seed = row$fit_seed,
    Qmin = row$Qmin,
    Qmax = row$Qmax,
    nstart = row$nstart,
    perturbation_rate = row$perturbation_rate,
    iter_max = row$iter_max,
    nb_cores = opts$nb_cores,
    rng_kind = rng_descriptor(),
    git_commit = git_commit(),
    slurm_job_id = Sys.getenv("SLURM_JOB_ID", unset = ""),
    slurm_array_job_id = Sys.getenv("SLURM_ARRAY_JOB_ID", unset = ""),
    slurm_array_task_id = Sys.getenv("SLURM_ARRAY_TASK_ID", unset = ""),
    selected_Q = selected_q,
    selected_ICL = selected_row$ICL,
    selected_loglikelihood = selected_row$loglikelihood,
    selected_iter = selected_row$iter,
    selected_non_empty_groups = selected_row$non_empty_groups,
    selected_validation_status = selected_row$validation_status,
    runtime_seconds = fit_result$elapsed_sec,
    membership_path = membership_path,
    per_q_path = per_q_path,
    input_checksums_path = checksum_path,
    R_version = R.version.string,
    dynsbm_version = as.character(utils::packageVersion("dynsbm")),
    overall_status = if (selected_pass) "PASS" else "FAIL",
    stringsAsFactors = FALSE
  )
  out_path <- file.path(RESULT_DIR, sprintf("task_%04d_summary.csv", row$task_index))
  utils::write.csv(summary, out_path, row.names = FALSE)
  print_json(list(
    status = summary$overall_status,
    task_index = row$task_index,
    scenario_id = row$scenario_id,
    condition_id = row$condition_id,
    external_run_id = row$external_run_id,
    fit_seed = row$fit_seed,
    selected_Q = selected_q,
    runtime_seconds = round(fit_result$elapsed_sec, 2),
    out = out_path
  ))
}

run_q_task <- function() {
  ensure_dirs()
  if (!requireNamespace("dynsbm", quietly = TRUE)) die("dynsbm package is not available")
  library(dynsbm)

  opts <- parse_run_args(args)
  tasks <- read_csv_simple(Q_TASK_PATH)
  row <- tasks[tasks$task_index == opts$task_index, ]
  if (nrow(row) != 1L) die("Expected exactly one Q task for task_index=", opts$task_index)
  row$Qmin <- as.integer(row$Q)
  row$Qmax <- as.integer(row$Q)
  row <- apply_fit_overrides(row, opts)
  q <- as.integer(row$Qmin)
  if (q != as.integer(row$Qmax)) die("run-q-task requires Qmin == Qmax")

  fit_result <- fit_once(row, opts$nb_cores, write_transitions = FALSE)
  per_q <- fit_result$per_q
  if (nrow(per_q) != 1L || as.integer(per_q$Q[[1]]) != q) die("Expected exactly one per-Q row for Q=", q)

  model <- fit_result$selected_model
  transition <- model_transition(model)
  membership_path <- file.path(
    Q_MEMBERSHIP_DIR,
    sprintf("repeat_%04d_task_%04d_Q%02d_membership.csv.gz", row$repeat_task_index, row$task_index, q)
  )
  transition_path <- file.path(
    Q_TRANSITION_DIR,
    sprintf("repeat_%04d_task_%04d_Q%02d_transition.csv", row$repeat_task_index, row$task_index, q)
  )
  summary_path <- file.path(
    Q_TASK_RESULT_DIR,
    sprintf("task_%04d_repeat_%04d_Q%02d_summary.csv", row$task_index, row$repeat_task_index, q)
  )
  checksum_path <- file.path(TABLE_DIR, sprintf("q_task_%04d_input_checksums.csv", row$task_index))

  write_membership(membership_path, model$membership)
  utils::write.csv(transition, transition_path, row.names = FALSE)
  utils::write.csv(fit_result$input_checksums, checksum_path, row.names = FALSE)

  selected_pass <- all(per_q$validation_status == "PASS") && isTRUE(fit_result$selected_validation$ok)
  summary <- data.frame(
    task_index = row$task_index,
    repeat_task_index = row$repeat_task_index,
    scenario_id = row$scenario_id,
    condition_id = row$condition_id,
    condition_index = row$condition_index,
    split = row$split,
    mu = row$mu,
    sparsity = row$sparsity,
    seed = row$seed,
    seed_num = row$seed_num,
    representation = fit_result$representation,
    edge_type = fit_result$edge_type,
    external_run_id = row$external_run_id,
    base_fit_seed = row$base_fit_seed,
    fit_seed = row$fit_seed,
    Q = q,
    nstart = row$nstart,
    perturbation_rate = row$perturbation_rate,
    iter_max = row$iter_max,
    nb_cores = opts$nb_cores,
    rng_kind = rng_descriptor(),
    git_commit = git_commit(),
    slurm_job_id = Sys.getenv("SLURM_JOB_ID", unset = ""),
    slurm_array_job_id = Sys.getenv("SLURM_ARRAY_JOB_ID", unset = ""),
    slurm_array_task_id = Sys.getenv("SLURM_ARRAY_TASK_ID", unset = ""),
    ICL = per_q$ICL,
    loglikelihood = per_q$loglikelihood,
    iter = per_q$iter,
    max_iter_reached = per_q$max_iter_reached,
    non_empty_groups = per_q$non_empty_groups,
    transition_row_sum_ok = per_q$transition_row_sum_ok,
    transition_col_sum_ok = per_q$transition_col_sum_ok,
    transition_row_sum_max_abs_error = per_q$transition_row_sum_max_abs_error,
    transition_col_sum_max_abs_error = per_q$transition_col_sum_max_abs_error,
    transition_stochastic_axis = per_q$transition_stochastic_axis,
    validation_status = per_q$validation_status,
    runtime_seconds = fit_result$elapsed_sec,
    membership_path = membership_path,
    transition_path = transition_path,
    input_checksums_path = checksum_path,
    R_version = R.version.string,
    dynsbm_version = as.character(utils::packageVersion("dynsbm")),
    overall_status = if (selected_pass) "PASS" else "FAIL",
    stringsAsFactors = FALSE
  )
  utils::write.csv(summary, summary_path, row.names = FALSE)
  print_json(list(
    status = summary$overall_status,
    task_index = row$task_index,
    repeat_task_index = row$repeat_task_index,
    scenario_id = row$scenario_id,
    condition_id = row$condition_id,
    external_run_id = row$external_run_id,
    fit_seed = row$fit_seed,
    Q = q,
    runtime_seconds = round(fit_result$elapsed_sec, 2),
    out = summary_path
  ))
}

repro_check <- function() {
  ensure_dirs()
  if (!requireNamespace("dynsbm", quietly = TRUE)) die("dynsbm package is not available")
  library(dynsbm)

  opts <- parse_run_args(args)
  tasks <- read_csv_simple(TASK_PATH)
  row <- tasks[tasks$task_index == opts$task_index, ]
  if (nrow(row) != 1L) die("Expected exactly one task for task_index=", opts$task_index)
  row <- apply_fit_overrides(row, opts)

  first <- fit_once(row, opts$nb_cores, write_transitions = FALSE)
  second <- fit_once(row, opts$nb_cores, write_transitions = FALSE)
  membership_identical <- identical(first$selected_model$membership, second$selected_model$membership)
  q_identical <- identical(first$selected_q, second$selected_q)
  per_q_icl_identical <- isTRUE(all.equal(first$per_q$ICL, second$per_q$ICL, tolerance = 0))
  status <- if (q_identical && membership_identical && per_q_icl_identical) "PASS" else "FAIL"
  out <- data.frame(
    task_index = row$task_index,
    scenario_id = row$scenario_id,
    condition_id = row$condition_id,
    external_run_id = row$external_run_id,
    fit_seed = row$fit_seed,
    nb_cores = opts$nb_cores,
    Qmin = row$Qmin,
    Qmax = row$Qmax,
    nstart = row$nstart,
    iter_max = row$iter_max,
    rng_kind = rng_descriptor(),
    git_commit = git_commit(),
    run1_selected_Q = first$selected_q,
    run2_selected_Q = second$selected_q,
    selected_Q_identical = q_identical,
    membership_identical = membership_identical,
    per_q_icl_identical = per_q_icl_identical,
    status = status,
    stringsAsFactors = FALSE
  )
  out_path <- file.path(
    REPORT_DIR,
    sprintf(
      "dsbm_repro_check_task_%04d_Q%02d_%02d_nstart%d_iter%d_nbcores_%d.csv",
      row$task_index, as.integer(row$Qmin), as.integer(row$Qmax),
      as.integer(row$nstart), as.integer(row$iter_max), opts$nb_cores
    )
  )
  utils::write.csv(out, out_path, row.names = FALSE)
  print_json(list(
    status = status,
    task_index = row$task_index,
    nb_cores = opts$nb_cores,
    fit_seed = row$fit_seed,
    selected_Q_identical = q_identical,
    membership_identical = membership_identical,
    per_q_icl_identical = per_q_icl_identical,
    out = out_path
  ))
  if (status != "PASS") quit(status = 1, save = "no")
}

entropy_counts <- function(tab) {
  p <- as.numeric(tab) / sum(tab)
  p <- p[p > 0]
  -sum(p * log(p))
}

compare_labels <- function(a, b) {
  a <- as.integer(a)
  b <- as.integer(b)
  n <- length(a)
  joint <- table(a, b)
  ha <- entropy_counts(rowSums(joint))
  hb <- entropy_counts(colSums(joint))
  hab <- entropy_counts(joint)
  mi <- ha + hb - hab
  nmi <- if ((ha + hb) == 0) 1 else (2 * mi / (ha + hb))
  vi <- ha + hb - 2 * mi
  c(nmi = nmi, vi = vi)
}

read_membership_vector <- function(path) {
  m <- read_csv_simple(path)
  as.integer(as.matrix(m[, grep("^week_", names(m)), drop = FALSE]))
}

summarise_results <- function() {
  ensure_dirs()
  tasks <- read_csv_simple(TASK_PATH)
  expected <- nrow(tasks)
  files <- list.files(RESULT_DIR, pattern = "^task_[0-9]+_summary\\.csv$", full.names = TRUE)
  if (length(files) == 0L) die("No task summary files found in ", RESULT_DIR)
  summaries <- do.call(rbind, lapply(files, read_csv_simple))
  utils::write.csv(summaries, file.path(TABLE_DIR, "dsbm_stability_run_summary.csv"), row.names = FALSE)
  missing_task_indices <- setdiff(tasks$task_index, summaries$task_index)
  failed_task_indices <- summaries$task_index[summaries$overall_status != "PASS"]
  retry_task_indices <- sort(unique(c(missing_task_indices, failed_task_indices)))
  retry_array_spec <- if (length(retry_task_indices) == 0L) "" else paste(retry_task_indices, collapse = ",")
  retry_table <- data.frame(
    task_index = retry_task_indices,
    retry_reason = ifelse(retry_task_indices %in% missing_task_indices, "missing_summary", "summary_status_fail"),
    stringsAsFactors = FALSE
  )
  utils::write.csv(retry_table, file.path(TABLE_DIR, "dsbm_stability_retry_tasks.csv"), row.names = FALSE)

  pair_rows <- data.frame()
  condition_rows <- data.frame()
  for (condition in sort(unique(tasks$condition_id))) {
    sub_all <- summaries[summaries$condition_id == condition, ]
    if (nrow(sub_all) == 0L) next
    sub <- sub_all[sub_all$overall_status == "PASS", ]
    pass_runs <- nrow(sub)
    selected_q_counts <- sort(table(sub$selected_Q), decreasing = TRUE)
    same_q_max_count <- if (length(selected_q_counts) == 0L) 0L else as.integer(selected_q_counts[[1]])
    selected_q_distribution <- if (length(selected_q_counts) == 0L) "" else paste(names(selected_q_counts), as.integer(selected_q_counts), sep = ":", collapse = ";")
    mem_vectors <- if (pass_runs > 0L) lapply(sub$membership_path, read_membership_vector) else list()
    if (length(mem_vectors) >= 2L) {
      pairs <- utils::combn(seq_along(mem_vectors), 2)
      vals <- apply(pairs, 2, function(idx) compare_labels(mem_vectors[[idx[[1]]]], mem_vectors[[idx[[2]]]]))
      for (j in seq_len(ncol(pairs))) {
        pair_rows <- rbind(pair_rows, data.frame(
          condition_id = condition,
          task_index_a = sub$task_index[pairs[1, j]],
          task_index_b = sub$task_index[pairs[2, j]],
          nmi = vals["nmi", j],
          vi = vals["vi", j],
          stringsAsFactors = FALSE
        ))
      }
      median_nmi <- stats::median(vals["nmi", ])
      median_vi <- stats::median(vals["vi", ])
    } else {
      median_nmi <- NA_real_
      median_vi <- NA_real_
    }

    if (pass_runs > 0L) {
      per_q_files <- sub$per_q_path
      per_q <- do.call(rbind, lapply(per_q_files, read_csv_simple))
      delta_12_11 <- per_q$ICL[per_q$Q == 12L] - per_q$ICL[per_q$Q == 11L]
      icl_range <- diff(range(sub$selected_ICL, finite = TRUE))
      loglikelihood_range <- diff(range(sub$selected_loglikelihood, finite = TRUE))
      median_delta_12_11 <- stats::median(delta_12_11, na.rm = TRUE)
    } else {
      icl_range <- NA_real_
      loglikelihood_range <- NA_real_
      median_delta_12_11 <- NA_real_
    }
    pass <- pass_runs >= 3L && same_q_max_count >= 4L && is.finite(median_nmi) && median_nmi >= 0.90
    condition_rows <- rbind(condition_rows, data.frame(
      condition_id = condition,
      condition_index = sub_all$condition_index[[1]],
      scenario_id = sub_all$scenario_id[[1]],
      completed_runs = nrow(sub_all),
      pass_runs = pass_runs,
      failed_runs = nrow(sub_all) - pass_runs,
      selected_q_distribution = selected_q_distribution,
      same_selected_q_max_count = same_q_max_count,
      median_pairwise_nmi = median_nmi,
      median_pairwise_vi = median_vi,
      icl_range = icl_range,
      loglikelihood_range = loglikelihood_range,
      median_selected_iter = if (pass_runs > 0L) stats::median(sub$selected_iter, na.rm = TRUE) else NA_real_,
      max_selected_iter = if (pass_runs > 0L) max(sub$selected_iter, na.rm = TRUE) else NA_real_,
      median_delta_12_11 = median_delta_12_11,
      stability_pass = pass,
      stringsAsFactors = FALSE
    ))
  }
  condition_rows <- condition_rows[order(condition_rows$condition_index), ]
  utils::write.csv(pair_rows, file.path(TABLE_DIR, "dsbm_stability_pairwise_repeat_summary.csv"), row.names = FALSE)
  utils::write.csv(condition_rows, file.path(TABLE_DIR, "dsbm_stability_condition_summary.csv"), row.names = FALSE)

  failed_conditions <- sum(!condition_rows$stability_pass)
  recommended_nstart <- if (failed_conditions >= 3L) 50L else NSTART_DEFAULT
  report_lines <- c(
    sprintf("dSBM binary stability pilot: %s", if (nrow(summaries) == expected) "COMPLETE" else "INCOMPLETE"),
    sprintf("expected_tasks: %d", expected),
    sprintf("completed_task_files: %d", nrow(summaries)),
    sprintf("conditions: %d", nrow(condition_rows)),
    sprintf("failed_conditions: %d", failed_conditions),
    sprintf("recommended_nstart: %d", recommended_nstart),
    sprintf("criterion: >=3 successful repeats, same selected Q in >=4/5 repeats, and median pairwise NMI >= 0.90"),
    sprintf("retry_task_indices: %s", if (nzchar(retry_array_spec)) retry_array_spec else "none"),
    sprintf("retry_command_template: rerun the task indices %s with the documented R command", if (nzchar(retry_array_spec)) retry_array_spec else "<none>"),
    "",
    "condition_id | selected_q_distribution | same_q_max | median_nmi | median_vi | stability_pass",
    apply(condition_rows, 1, function(x) paste(
      x[["condition_id"]], x[["selected_q_distribution"]], x[["same_selected_q_max_count"]],
      sprintf("%.6f", as.numeric(x[["median_pairwise_nmi"]])),
      sprintf("%.6f", as.numeric(x[["median_pairwise_vi"]])),
      x[["stability_pass"]],
      sep = " | "
    ))
  )
  report_path <- file.path(REPORT_DIR, "dsbm_stability_pilot_summary.txt")
  writeLines(report_lines, report_path)
  print_json(list(
    status = if (nrow(summaries) == expected) "PASS" else "INCOMPLETE",
    n_task_files = nrow(summaries),
    expected_tasks = expected,
    retry_task_count = length(retry_task_indices),
    retry_array_spec = retry_array_spec,
    failed_conditions = failed_conditions,
    recommended_nstart = recommended_nstart,
    condition_summary = file.path(TABLE_DIR, "dsbm_stability_condition_summary.csv"),
    report = report_path
  ))
}

summarise_q_results <- function() {
  ensure_dirs()
  tasks <- read_csv_simple(Q_TASK_PATH)
  expected <- nrow(tasks)
  files <- list.files(Q_TASK_RESULT_DIR, pattern = "^task_[0-9]+_repeat_[0-9]+_Q[0-9]+_summary\\.csv$", full.names = TRUE)
  if (length(files) == 0L) die("No Q-task summary files found in ", Q_TASK_RESULT_DIR)
  q_summaries <- do.call(rbind, lapply(files, read_csv_simple))
  utils::write.csv(q_summaries, file.path(TABLE_DIR, "dsbm_stability_q_task_summary.csv"), row.names = FALSE)

  missing_task_indices <- setdiff(tasks$task_index, q_summaries$task_index)
  failed_task_indices <- q_summaries$task_index[q_summaries$overall_status != "PASS"]
  retry_task_indices <- sort(unique(c(missing_task_indices, failed_task_indices)))
  retry_array_spec <- if (length(retry_task_indices) == 0L) "" else paste(retry_task_indices, collapse = ",")
  retry_table <- data.frame(
    task_index = retry_task_indices,
    retry_reason = ifelse(retry_task_indices %in% missing_task_indices, "missing_q_summary", "q_summary_status_fail"),
    stringsAsFactors = FALSE
  )
  utils::write.csv(retry_table, file.path(TABLE_DIR, "dsbm_stability_q_retry_tasks.csv"), row.names = FALSE)

  repeat_rows <- data.frame()
  expected_q <- QMIN:QMAX
  for (repeat_id in sort(unique(tasks$repeat_task_index))) {
    task_sub <- tasks[tasks$repeat_task_index == repeat_id, ]
    sub_all <- q_summaries[q_summaries$repeat_task_index == repeat_id, ]
    sub <- sub_all[sub_all$overall_status == "PASS", ]
    completed_q <- sort(unique(as.integer(sub$Q)))
    all_q_complete <- setequal(completed_q, expected_q)
    selected_Q <- NA_integer_
    selected_ICL <- NA_real_
    selected_membership_path <- ""
    selected_task_index <- NA_integer_
    repeat_status <- "INCOMPLETE"
    if (all_q_complete) {
      best_icl <- max(sub$ICL)
      selected_Q <- min(sub$Q[abs(sub$ICL - best_icl) <= 1e-8])
      selected <- sub[sub$Q == selected_Q, ][1, ]
      selected_ICL <- selected$ICL
      selected_membership_path <- selected$membership_path
      selected_task_index <- selected$task_index
      repeat_status <- "PASS"
    }
    repeat_rows <- rbind(repeat_rows, data.frame(
      repeat_task_index = repeat_id,
      scenario_id = task_sub$scenario_id[[1]],
      condition_id = task_sub$condition_id[[1]],
      condition_index = task_sub$condition_index[[1]],
      split = task_sub$split[[1]],
      mu = task_sub$mu[[1]],
      sparsity = task_sub$sparsity[[1]],
      seed = task_sub$seed[[1]],
      seed_num = task_sub$seed_num[[1]],
      external_run_id = task_sub$external_run_id[[1]],
      base_fit_seed = task_sub$base_fit_seed[[1]],
      fit_seed_values = paste(task_sub$fit_seed, collapse = ";"),
      expected_q_count = length(expected_q),
      completed_q_count = length(completed_q),
      completed_q_values = paste(completed_q, collapse = ";"),
      all_q_complete = all_q_complete,
      selected_Q = selected_Q,
      selected_ICL = selected_ICL,
      selected_membership_path = selected_membership_path,
      selected_task_index = selected_task_index,
      repeat_status = repeat_status,
      stringsAsFactors = FALSE
    ))
  }
  utils::write.csv(repeat_rows, file.path(TABLE_DIR, "dsbm_stability_q_repeat_summary.csv"), row.names = FALSE)

  pair_rows <- data.frame()
  condition_rows <- data.frame()
  for (condition in sort(unique(tasks$condition_id))) {
    sub_all <- repeat_rows[repeat_rows$condition_id == condition, ]
    if (nrow(sub_all) == 0L) next
    sub <- sub_all[sub_all$repeat_status == "PASS", ]
    pass_runs <- nrow(sub)
    selected_q_counts <- sort(table(sub$selected_Q), decreasing = TRUE)
    same_q_max_count <- if (length(selected_q_counts) == 0L) 0L else as.integer(selected_q_counts[[1]])
    selected_q_distribution <- if (length(selected_q_counts) == 0L) "" else paste(names(selected_q_counts), as.integer(selected_q_counts), sep = ":", collapse = ";")
    mem_vectors <- if (pass_runs > 0L) lapply(sub$selected_membership_path, read_membership_vector) else list()
    if (length(mem_vectors) >= 2L) {
      pairs <- utils::combn(seq_along(mem_vectors), 2)
      vals <- apply(pairs, 2, function(idx) compare_labels(mem_vectors[[idx[[1]]]], mem_vectors[[idx[[2]]]]))
      for (j in seq_len(ncol(pairs))) {
        pair_rows <- rbind(pair_rows, data.frame(
          condition_id = condition,
          repeat_task_index_a = sub$repeat_task_index[pairs[1, j]],
          repeat_task_index_b = sub$repeat_task_index[pairs[2, j]],
          nmi = vals["nmi", j],
          vi = vals["vi", j],
          stringsAsFactors = FALSE
        ))
      }
      median_nmi <- stats::median(vals["nmi", ])
      median_vi <- stats::median(vals["vi", ])
    } else {
      median_nmi <- NA_real_
      median_vi <- NA_real_
    }
    condition_q <- q_summaries[q_summaries$condition_id == condition & q_summaries$overall_status == "PASS", ]
    delta_12_11 <- rep(NA_real_, pass_runs)
    if (nrow(condition_q) > 0L) {
      delta_rows <- data.frame()
      for (repeat_id in unique(condition_q$repeat_task_index)) {
        one <- condition_q[condition_q$repeat_task_index == repeat_id, ]
        if (all(c(11L, 12L) %in% one$Q)) {
          delta_rows <- rbind(delta_rows, data.frame(delta = one$ICL[one$Q == 12L][1] - one$ICL[one$Q == 11L][1]))
        }
      }
      delta_12_11 <- delta_rows$delta
    }
    pass <- pass_runs >= 4L && same_q_max_count >= 4L && is.finite(median_nmi) && median_nmi >= 0.90
    condition_rows <- rbind(condition_rows, data.frame(
      condition_id = condition,
      condition_index = sub_all$condition_index[[1]],
      scenario_id = sub_all$scenario_id[[1]],
      completed_repeats = nrow(sub_all),
      pass_runs = pass_runs,
      failed_or_incomplete_runs = nrow(sub_all) - pass_runs,
      selected_q_distribution = selected_q_distribution,
      same_selected_q_max_count = same_q_max_count,
      median_pairwise_nmi = median_nmi,
      median_pairwise_vi = median_vi,
      median_delta_12_11 = stats::median(delta_12_11, na.rm = TRUE),
      stability_pass = pass,
      stringsAsFactors = FALSE
    ))
  }
  condition_rows <- condition_rows[order(condition_rows$condition_index), ]
  utils::write.csv(pair_rows, file.path(TABLE_DIR, "dsbm_stability_q_pairwise_repeat_summary.csv"), row.names = FALSE)
  utils::write.csv(condition_rows, file.path(TABLE_DIR, "dsbm_stability_q_condition_summary.csv"), row.names = FALSE)

  failed_conditions <- sum(!condition_rows$stability_pass)
  recommended_nstart <- if (failed_conditions >= 3L) 50L else NSTART_DEFAULT
  report_lines <- c(
    sprintf("dSBM binary per-Q stability pilot: %s", if (nrow(q_summaries) == expected) "COMPLETE" else "INCOMPLETE"),
    sprintf("expected_q_tasks: %d", expected),
    sprintf("completed_q_task_files: %d", nrow(q_summaries)),
    sprintf("retry_q_task_count: %d", length(retry_task_indices)),
    sprintf("retry_q_task_indices: %s", if (nzchar(retry_array_spec)) retry_array_spec else "none"),
    sprintf("conditions: %d", nrow(condition_rows)),
    sprintf("failed_conditions: %d", failed_conditions),
    sprintf("recommended_nstart: %d", recommended_nstart),
    "criterion: all Q=2..12 complete per repeat; >=4 successful repeats per condition; same selected Q in >=4/5 repeats; median pairwise NMI >= 0.90",
    "",
    "condition_id | selected_q_distribution | same_q_max | median_nmi | median_vi | stability_pass",
    apply(condition_rows, 1, function(x) paste(
      x[["condition_id"]], x[["selected_q_distribution"]], x[["same_selected_q_max_count"]],
      sprintf("%.6f", as.numeric(x[["median_pairwise_nmi"]])),
      sprintf("%.6f", as.numeric(x[["median_pairwise_vi"]])),
      x[["stability_pass"]],
      sep = " | "
    ))
  )
  report_path <- file.path(REPORT_DIR, "dsbm_stability_q_pilot_summary.txt")
  writeLines(report_lines, report_path)
  print_json(list(
    status = if (nrow(q_summaries) == expected) "PASS" else "INCOMPLETE",
    n_q_task_files = nrow(q_summaries),
    expected_q_tasks = expected,
    retry_q_task_count = length(retry_task_indices),
    retry_q_array_spec = retry_array_spec,
    failed_conditions = failed_conditions,
    recommended_nstart = recommended_nstart,
    condition_summary = file.path(TABLE_DIR, "dsbm_stability_q_condition_summary.csv"),
    report = report_path
  ))
}

usage <- function() {
  cat("Usage:\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R prepare\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R prepare-q\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R repro-check --task-index N [--nb-cores 4] [--qmin 2 --qmax 3 --nstart 25 --iter-max 15]\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R run-task --task-index N [--nb-cores 4]\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R run-q-task --task-index N [--nb-cores 4]\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R summarise\n")
  cat("  Rscript --vanilla 02_methods/dsbm/dsbm_binary_stability_pilot.R summarise-q\n")
}

if (length(args) < 1L) {
  usage()
  quit(status = 2, save = "no")
}

cmd <- args[[1]]
if (cmd == "prepare") {
  prepare_tasks()
} else if (cmd == "prepare-q") {
  prepare_q_tasks()
} else if (cmd == "run-task") {
  run_task()
} else if (cmd == "run-q-task") {
  run_q_task()
} else if (cmd == "repro-check") {
  repro_check()
} else if (cmd == "summarise") {
  summarise_results()
} else if (cmd == "summarise-q") {
  summarise_q_results()
} else {
  usage()
  die("Unknown command: ", cmd)
}
