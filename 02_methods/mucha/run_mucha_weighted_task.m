function run_mucha_weighted_task(task_index, task_csv)
% Run one Mucha GenLouvain weighted task from a manifest row.
%
% Usage from project root:
%   matlab -batch "addpath('02_code'); run_mucha_weighted_task(1, '...tasks.csv')"

task_index = str2double(string(task_index));
if nargin < 2 || strlength(string(task_csv)) == 0
    task_csv = fullfile('03_experiments', 'phase2_mucha_weighted', 'configs', 'mucha_weighted_pilot4_tasks.csv');
end

overall_tic = tic;
project_root = pwd;
source_dir = fullfile(project_root, 'external', 'GenLouvain-2.2');
if ~exist(source_dir, 'dir')
    error('GenLouvain source directory not found: %s', source_dir);
end
addpath(genpath(source_dir));
[git_status, git_commit_raw] = system(sprintf('git -C "%s" rev-parse HEAD', source_dir));
if git_status == 0
    genlouvain_commit = string(strtrim(git_commit_raw));
else
    genlouvain_commit = "UNAVAILABLE";
end
mex_files = dir(fullfile(source_dir, '**', ['*.' mexext]));
mex_hash_rows = strings(numel(mex_files), 1);
for k = 1:numel(mex_files)
    mex_path_k = fullfile(mex_files(k).folder, mex_files(k).name);
    [hash_status, hash_raw] = system(sprintf('sha256sum "%s"', mex_path_k));
    if hash_status == 0
        parts = strsplit(strtrim(hash_raw));
        mex_hash_rows(k) = string(mex_path_k) + "=" + string(parts{1});
    else
        mex_hash_rows(k) = string(mex_path_k) + "=UNAVAILABLE";
    end
end

tasks = readtable(task_csv, 'TextType', 'string');
row = tasks(tasks.task_index == task_index, :);
if height(row) ~= 1
    error('Expected exactly one row for task_index=%d, found %d', task_index, height(row));
end

rng(row.algorithm_seed(1), 'twister');
rng_state = rng;

N = 1000;
T = 30;
scenario_id = char(row.scenario_id(1));
split_name = char(row.split(1));
gamma = row.gamma(1);
alpha = row.alpha(1);
omega = row.omega(1);
if any(strcmp(row.Properties.VariableNames, 'output_dir')) && strlength(string(row.output_dir(1))) > 0
    output_root = char(row.output_dir(1));
else
    output_root = fullfile(project_root, '03_experiments', 'phase2_mucha_weighted');
end
if ~isfolder(output_root) && ~startsWith(string(output_root), filesep)
    output_root = fullfile(project_root, output_root);
end

startup_seconds = toc(overall_tic);

A = cell(T, 1);
total_intralayer_weight = 0;
for week = 0:(T - 1)
    edge_path = fullfile(project_root, '01_data', 'synthetic', 'case2', split_name, 'graphs', ...
        sprintf('%s_week%02d_edges.csv', scenario_id, week));
    edges = readtable(edge_path);
    if isempty(edges)
        error('Empty edge file: %s', edge_path);
    end
    s = double(edges.source) + 1;
    t = double(edges.target) + 1;
    if any(s == t)
        error('Self-loop found in %s', edge_path);
    end
    if min([s; t]) < 1 || max([s; t]) > N
        error('Node id out of range in %s', edge_path);
    end
    if ~ismember('weight', edges.Properties.VariableNames)
        error('Missing weight column in %s', edge_path);
    end
    weights = double(edges.weight);
    if any(~isfinite(weights)) || any(weights <= 0)
        error('Non-finite or non-positive weight in %s', edge_path);
    end
    raw_pairs = sort([s, t], 2);
    [pairs, ia] = unique(raw_pairs, 'rows', 'stable');
    if size(pairs, 1) ~= size(raw_pairs, 1)
        error('Duplicate undirected edge in %s', edge_path);
    end
    weights = weights(ia);
    total_intralayer_weight = total_intralayer_weight + sum(weights);
    A{week + 1} = sparse( ...
        [pairs(:, 1); pairs(:, 2)], ...
        [pairs(:, 2); pairs(:, 1)], ...
        [weights; weights], N, N);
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
    % The ordinal postprocess only relabels communities for temporal label
    % continuity. The v9 evaluator reconstructs events from node sets, so raw
    % GenLouvain labels remain valid when assignmentoptimal/MEX postprocess
    % fails transiently.
    postprocess_status = "RAW_LABEL_FALLBACK";
    postprocess_error = string(ME.identifier) + ": " + string(ME.message);
    warning('Mucha:PostprocessFallback', ...
        'postprocess_ordinal_multilayer failed; using raw labels. %s', ME.message);
end
membership = reshape(S, N, T);

membership_dir = fullfile(output_root, 'memberships');
result_dir = fullfile(output_root, 'task_results');
if ~exist(membership_dir, 'dir'), mkdir(membership_dir); end
if ~exist(result_dir, 'dir'), mkdir(result_dir); end

membership_path = fullfile(membership_dir, sprintf('task_%04d_membership.csv', task_index));
node_id = (0:(N - 1))';
M = array2table([node_id, membership], 'VariableNames', ["node_id", "week_" + compose('%02d', 0:(T - 1))]);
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

same_node = 0;
total_node_transitions = N * (T - 1);
for week = 1:(T - 1)
    same_node = same_node + sum(membership(:, week) == membership(:, week + 1));
end
mean_persistence = same_node / total_node_transitions;
mean_turnover = 1 - mean_persistence;
proxy_event_count = sum(abs(diff(k_by_week)) > 0);

result_path = fullfile(result_dir, sprintf('task_%04d_summary.csv', task_index));
out = table();
out.task_index = task_index;
out.scenario_id = string(scenario_id);
out.condition_id = row.condition_id(1);
out.split = string(split_name);
out.mu = row.mu(1);
out.sparsity = row.sparsity(1);
out.data_seed_number = row.data_seed_number(1);
out.representation = row.representation(1);
out.calibration_stage = row.calibration_stage(1);
out.gamma = gamma;
out.gamma_index = row.gamma_index(1);
out.alpha = alpha;
out.alpha_index = row.alpha_index(1);
out.omega = omega;
out.repeat_id = row.repeat_id(1);
out.algorithm_seed = row.algorithm_seed(1);
out.randmove = row.randmove(1);
out.randord = 1;
out.postprocess_status = postprocess_status;
out.postprocess_error = postprocess_error;
out.multislice_modularity = Q_norm;
out.optimiser_iterations = n_it;
out.mean_k = mean(k_by_week);
out.min_k = min(k_by_week);
out.max_k = max(k_by_week);
out.mean_singleton_rate = mean(singleton_rate);
out.mean_largest_community_share = mean(largest_share);
out.mean_persistence = mean_persistence;
out.mean_turnover = mean_turnover;
out.proxy_event_count = proxy_event_count;
out.scenario_weight_scale = row.scenario_weight_scale(1);
out.total_intralayer_weight = total_intralayer_weight;
out.total_interslice_weight = omega * N * (T - 1);
out.interslice_to_intralayer_ratio = out.total_interslice_weight / max(total_intralayer_weight, eps);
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
out.membership_path = string(membership_path);
out.overall_status = "PASS";
writetable(out, result_path);

fprintf('{"status":"PASS","task_index":%d,"scenario_id":"%s","alpha":%g,"gamma":%g,"runtime_seconds":%.3f,"out":"%s"}\n', ...
    task_index, scenario_id, alpha, gamma, out.runtime_seconds, result_path);
end
