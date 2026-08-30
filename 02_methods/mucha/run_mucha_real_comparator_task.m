function run_mucha_real_comparator_task(task_index, task_csv)
% Run one frozen real-data weighted Mucha comparator task.
%
% This is intentionally separate from run_mucha_weighted_task.m, whose
% synthetic contract is fixed at N=1000 and T=30.

task_index = str2double(string(task_index));
if nargin < 2 || strlength(string(task_csv)) == 0
    task_csv = fullfile( ...
        '03_experiments', 'phase2_real_exploratory_comparator', ...
        'configs', 'real_comparator_tasks.csv');
end

overall_tic = tic;
project_root = pwd;
source_dir = fullfile(project_root, 'external', 'GenLouvain-2.2');
if ~exist(source_dir, 'dir')
    error('GenLouvain source directory not found: %s', source_dir);
end
addpath(genpath(source_dir));

tasks = readtable(task_csv, 'TextType', 'string');
row = tasks(tasks.task_index == task_index, :);
if height(row) ~= 1
    error('Expected one row for task_index=%d, found %d', ...
        task_index, height(row));
end
if string(row.method(1)) ~= "mucha"
    error('Task %d is not a Mucha task', task_index);
end

N = double(row.n_nodes(1));
T = double(row.t_weeks(1));
gamma = double(row.gamma(1));
alpha = double(row.alpha(1));
omega = double(row.omega(1));
external_run_id = double(row.external_run_id(1));
fit_seed = double(row.fit_seed(1));
weight_scale = double(row.scenario_weight_scale(1));

if N ~= 250 || T ~= 117
    error('Frozen real dimensions mismatch: N=%d T=%d', N, T);
end
if abs(gamma - 1.75) > 1e-12 || abs(alpha - 0.05) > 1e-12
    error('Frozen Mucha gamma/alpha mismatch');
end
if fit_seed ~= 920000 + 100 * external_run_id
    error('Frozen Mucha seed rule mismatch');
end
if abs(omega - alpha * weight_scale) > ...
        1e-12 * max(1, abs(alpha * weight_scale))
    error('Frozen Mucha omega rule mismatch');
end

rng(fit_seed, 'twister');
rng_state = rng;

input_graph_dir = char(row.input_graph_dir(1));
if ~isfolder(input_graph_dir) && ~startsWith(string(input_graph_dir), filesep)
    input_graph_dir = fullfile(project_root, input_graph_dir);
end
output_root = char(row.output_dir(1));
if ~isfolder(output_root) && ~startsWith(string(output_root), filesep)
    output_root = fullfile(project_root, output_root);
end

[git_status, git_commit_raw] = system( ...
    sprintf('git -C "%s" rev-parse HEAD', source_dir));
if git_status == 0
    genlouvain_commit = string(strtrim(git_commit_raw));
else
    genlouvain_commit = "UNAVAILABLE";
end
mex_files = dir(fullfile(source_dir, '**', ['*.' mexext]));
mex_hash_rows = strings(numel(mex_files), 1);
for k = 1:numel(mex_files)
    mex_path_k = fullfile(mex_files(k).folder, mex_files(k).name);
    [hash_status, hash_raw] = system( ...
        sprintf('sha256sum "%s"', mex_path_k));
    if hash_status == 0
        parts = strsplit(strtrim(hash_raw));
        mex_hash_rows(k) = string(mex_path_k) + "=" + string(parts{1});
    else
        mex_hash_rows(k) = string(mex_path_k) + "=UNAVAILABLE";
    end
end

startup_seconds = toc(overall_tic);
A = cell(T, 1);
total_intralayer_weight = 0;
edge_counts = zeros(T, 1);
for week = 0:(T - 1)
    edge_path = fullfile( ...
        input_graph_dir, ...
        sprintf('real_retail_250_week%02d_edges.csv', week));
    edges = readtable(edge_path);
    required = ["source", "target", "weight"];
    if ~all(ismember(required, string(edges.Properties.VariableNames)))
        error('Missing required edge columns in %s', edge_path);
    end
    if isempty(edges)
        error('Empty edge file: %s', edge_path);
    end
    s = double(edges.source) + 1;
    t = double(edges.target) + 1;
    weights = double(edges.weight);
    if any(s == t)
        error('Self-loop found in %s', edge_path);
    end
    if min([s; t]) < 1 || max([s; t]) > N
        error('Node id out of range in %s', edge_path);
    end
    if any(~isfinite(weights)) || any(weights <= 0)
        error('Non-finite or non-positive weight in %s', edge_path);
    end
    raw_pairs = sort([s, t], 2);
    [pairs, ia] = unique(raw_pairs, 'rows', 'stable');
    if size(pairs, 1) ~= size(raw_pairs, 1)
        error('Duplicate undirected edge in %s', edge_path);
    end
    weights = weights(ia);
    edge_counts(week + 1) = size(pairs, 1);
    total_intralayer_weight = total_intralayer_weight + sum(weights);
    A{week + 1} = sparse( ...
        [pairs(:, 1); pairs(:, 2)], ...
        [pairs(:, 2); pairs(:, 1)], ...
        [weights; weights], N, N);
end

expected_total = double(row.total_intralayer_weight(1));
if abs(total_intralayer_weight - expected_total) > ...
        1e-8 * max(1, abs(expected_total))
    error('Total intralayer weight differs from frozen manifest');
end

optim_tic = tic;
[B, mm] = multiord(A, gamma, omega);
[S, Q, n_it] = iterated_genlouvain(B, 10000, 0, 1, 'moverandw');
optimisation_seconds = toc(optim_tic);
Q_norm = Q / mm;

postprocess_status = "PASS";
postprocess_error = "";
try
    S = postprocess_ordinal_multilayer(S, T);
catch ME
    postprocess_status = "RAW_LABEL_FALLBACK";
    postprocess_error = string(ME.identifier) + ": " + string(ME.message);
    warning('Mucha:PostprocessFallback', ...
        'Ordinal postprocess failed; retaining raw labels. %s', ME.message);
end
membership = reshape(S, N, T);
if any(~isfinite(membership), 'all')
    error('Non-finite Mucha membership labels');
end

membership_dir = fullfile(output_root, 'memberships');
result_dir = fullfile(output_root, 'task_results');
if ~exist(membership_dir, 'dir'), mkdir(membership_dir); end
if ~exist(result_dir, 'dir'), mkdir(result_dir); end

membership_path = fullfile( ...
    membership_dir, sprintf('task_%04d_membership.csv', task_index));
node_id = (0:(N - 1))';
M = array2table( ...
    [node_id, membership], ...
    'VariableNames', ["node_id", "week_" + compose('%02d', 0:(T - 1))]);
writetable(M, membership_path);

k_by_week = zeros(T, 1);
singleton_rate = zeros(T, 1);
largest_share = zeros(T, 1);
for week = 1:T
    labels = membership(:, week);
    groups = unique(labels);
    counts = zeros(numel(groups), 1);
    for i = 1:numel(groups)
        counts(i) = sum(labels == groups(i));
    end
    k_by_week(week) = numel(groups);
    singleton_rate(week) = sum(counts == 1) / max(numel(groups), 1);
    largest_share(week) = max(counts) / N;
end

result_path = fullfile( ...
    result_dir, sprintf('task_%04d_summary.csv', task_index));
out = table();
out.task_index = task_index;
out.method = "mucha";
out.method_variant = row.method_variant(1);
out.scenario_id = row.scenario_id(1);
out.representation = "weighted";
out.external_run_id = external_run_id;
out.fit_seed = fit_seed;
out.gamma = gamma;
out.alpha = alpha;
out.omega = omega;
out.randmove = "moverandw";
out.randord = 1;
out.postprocess_status = postprocess_status;
out.postprocess_error = postprocess_error;
out.mean_k = mean(k_by_week);
out.min_k = min(k_by_week);
out.max_k = max(k_by_week);
out.mean_singleton_rate = mean(singleton_rate);
out.mean_largest_community_share = mean(largest_share);
out.mean_objective_within_method = Q_norm;
out.objective_name = "multislice_modularity";
out.optimiser_iterations = n_it;
out.mean_edges_per_week = mean(edge_counts);
out.scenario_weight_scale = weight_scale;
out.total_intralayer_weight = total_intralayer_weight;
out.total_interslice_weight = omega * N * (T - 1);
out.interslice_to_intralayer_ratio = ...
    out.total_interslice_weight / max(total_intralayer_weight, eps);
out.runtime_seconds = toc(overall_tic);
out.matlab_startup_seconds = startup_seconds;
out.optimisation_seconds = optimisation_seconds;
out.matlab_version = string(version);
out.mexext = string(mexext);
out.genlouvain_path = string(which('iterated_genlouvain'));
out.genlouvain_commit = genlouvain_commit;
out.genlouvain_mex_sha256 = strjoin(mex_hash_rows, ';');
out.rng_type = string(rng_state.Type);
out.rng_seed = rng_state.Seed;
out.slurm_array_job_id = string(getenv('SLURM_ARRAY_JOB_ID'));
out.slurm_array_task_id = string(getenv('SLURM_ARRAY_TASK_ID'));
out.membership_path = string(membership_path);
out.validation_status = "PASS";
out.overall_status = "PASS";
writetable(out, result_path);

fprintf(['{"status":"PASS","task_index":%d,"method":"mucha",' ...
    '"external_run_id":%d,"runtime_seconds":%.3f,"out":"%s"}\n'], ...
    task_index, external_run_id, out.runtime_seconds, result_path);
end

