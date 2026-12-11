function results = test_methods()
% Test NCG and Modified Newton with exact derivatives
% Results are grouped by problem and method, without reference solvers

% Locate the source folder from the project structure
testFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(testFolder);
sourceFolder = fullfile(projectFolder, 'src');

% Folder for the optimization test results
resultsFolder = fullfile(projectFolder, 'test_results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

if isfolder(sourceFolder) == false
    error('Source folder not found: %s', sourceFolder)
end
addpath(sourceFolder);

% Check that the methods and problem functions are available
required = {'ncg_backtrack', 'modnewton_backtrack', 'rate_of_convergence', ...
    'f_diag', 'gradf_diag', 'hessf_diag', ...
    'f_nondiag', 'gradf_nondiag', 'hessf_nondiag'};
for j = 1:length(required)
    assert(exist(required{j}, 'file') > 0, 'Missing function: %s', required{j})
end

% Parameters from the previous tests
dimensions = [2, 10^3, 10^5];
kmax_ncg = [500, 5000, 10000];
tolgrad_diag_ncg = [1e-6, 2e-5, 1e-2];
beta_diag = [1, 1e-3, 1e-3];
c1 = 1e-4;
rho = 0.5;
alpha0 = 1;
bkmax = 50;

% Save the Command Window output in one text file

% Save the Command Window output in the test_results folder
resultsFile = fullfile(resultsFolder, ...
    'ncg_modnewton_results.txt');

% Replace the previous results instead of appending to them
if isfile(resultsFile)
    delete(resultsFile);
end

diary(resultsFile);
diary on

fprintf('NUMERICAL OPTIMIZATION - TEST RESULTS\n');
fprintf('Exact derivatives and suggested starting points\n');
fprintf('p = 4 for Appendix A.2\n');
fprintf('A run is marked as converged only when ||grad f|| <= tolgrad\n');

% Initialize an empty structure with the same fields as make_result
run_results = struct('Problem', {}, 'Method', {}, 'n', {}, ...
    'Kmax', {}, 'Tolgrad', {}, 'Beta', {}, 'F', {}, ...
    'GradNorm', {}, 'Iterations', {}, 'Backtracks', {}, ...
    'Q', {}, 'Seconds', {}, 'Converged', {}, 'Flag', {}, 'QNote', {});
row = 0;

% ============================================================
% DIAGONAL FUNCTION - Appendix A.2
% ============================================================
fprintf('\n============================================================\n');
fprintf('DIAGONAL FUNCTION - Appendix A.2\n');
fprintf('============================================================\n');

% NCG - Fletcher-Reeves (Point 2)
fprintf('\n--- NONLINEAR CONJUGATE GRADIENT (FR) ---\n');
for t = 1:length(dimensions)
    n = dimensions(t);
    x0 = ones(n, 1);
    f = @(x) f_diag(x, 4);
    gradf = @(x) gradf_diag(x, 4);
    kmax = kmax_ncg(t);
    tolgrad = tolgrad_diag_ncg(t);
    btmax = 50;
    type = "FR";

    tic
    [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
        ncg_backtrack(x0, f, gradf, kmax, tolgrad, c1, rho, btmax, type, alpha0);
    elapsed_time = toc;

    check_outputs(x0, f, gradf, xk, fk, gradfk_norm, k, xseq, btseq);
    row = row + 1;
    run_results(row) = make_result("Appendix A.2", "NCG-FR", n, kmax, ...
        tolgrad, NaN, fk, gradfk_norm, k, btseq, q_exp, q_note, flag, elapsed_time);
    print_result(run_results(row), f(x0), xk);
end

% Modified Newton (Point 2)
fprintf('\n--- MODIFIED NEWTON ---\n');
for t = 1:length(dimensions)
    n = dimensions(t);
    x0 = ones(n, 1);
    f = @(x) f_diag(x, 4);
    gradf = @(x) gradf_diag(x, 4);
    Hessf = @(x) hessf_diag(x, 4);
    kmax = 100;
    tolgrad = 1e-6;
    btmax = 50;
    beta = beta_diag(t);

    tic
    [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
        modnewton_backtrack(x0, f, gradf, Hessf, kmax, tolgrad, ...
        c1, rho, btmax, bkmax, beta);
    elapsed_time = toc;

    check_outputs(x0, f, gradf, xk, fk, gradfk_norm, k, xseq, btseq);
    row = row + 1;
    run_results(row) = make_result("Appendix A.2", "Modified Newton", n, kmax, ...
        tolgrad, beta, fk, gradfk_norm, k, btseq, q_exp, q_note, flag, elapsed_time);
    print_result(run_results(row), f(x0), xk);
end

% ============================================================
% NON-DIAGONAL FUNCTION - Problem 79
% ============================================================
fprintf('\n============================================================\n');
fprintf('NON-DIAGONAL FUNCTION - Problem 79\n');
fprintf('============================================================\n');

% NCG - Polak-Ribiere (Point 1)
fprintf('\n--- NONLINEAR CONJUGATE GRADIENT (PR) ---\n');
for t = 1:length(dimensions)
    n = dimensions(t);
    x0 = -ones(n, 1);
    f = @f_nondiag;
    gradf = @gradf_nondiag;
    kmax = kmax_ncg(t);
    tolgrad = 1e-6;
    btmax = 35;
    type = "PR";

    tic
    [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
        ncg_backtrack(x0, f, gradf, kmax, tolgrad, c1, rho, btmax, type, alpha0);
    elapsed_time = toc;

    check_outputs(x0, f, gradf, xk, fk, gradfk_norm, k, xseq, btseq);
    row = row + 1;
    run_results(row) = make_result("Problem 79", "NCG-PR", n, kmax, ...
        tolgrad, NaN, fk, gradfk_norm, k, btseq, q_exp, q_note, flag, elapsed_time);
    print_result(run_results(row), f(x0), xk);
end

% Modified Newton (Point 1)
fprintf('\n--- MODIFIED NEWTON ---\n');
for t = 1:length(dimensions)
    n = dimensions(t);
    x0 = -ones(n, 1);
    f = @f_nondiag;
    gradf = @gradf_nondiag;
    Hessf = @hessf_nondiag;
    kmax = 100;
    tolgrad = 1e-6;
    btmax = 35;
    beta = 1e-3;

    tic
    [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note, flag] = ...
        modnewton_backtrack(x0, f, gradf, Hessf, kmax, tolgrad, ...
        c1, rho, btmax, bkmax, beta);
    elapsed_time = toc;

    check_outputs(x0, f, gradf, xk, fk, gradfk_norm, k, xseq, btseq);
    row = row + 1;
    run_results(row) = make_result("Problem 79", "Modified Newton", n, kmax, ...
        tolgrad, beta, fk, gradfk_norm, k, btseq, q_exp, q_note, flag, elapsed_time);
    print_result(run_results(row), f(x0), xk);
end

% Final summary of the actual runs only
results = struct2table(run_results);
fprintf('\n============================================================\n');
fprintf('TOTAL RUNS: %d\n', height(results));
fprintf('GRADIENT TOLERANCE SATISFIED: %d\n', sum(results.Converged));
fprintf('OTHER STOPPING REASONS: %d\n', sum(results.Converged == false));

diary off
fprintf('\nResults saved in %s\n', resultsFile);
end

function entry = make_result(problem, method, n, kmax, tolgrad, beta, ...
    fk, gradfk_norm, k, btseq, q_exp, q_note, flag, elapsed_time)
% Store the same quantities for both optimization methods
entry = struct('Problem', string(problem), 'Method', string(method), ...
    'n', n, 'Kmax', kmax, 'Tolgrad', tolgrad, 'Beta', beta, ...
    'F', fk, 'GradNorm', gradfk_norm, 'Iterations', k, ...
    'Backtracks', sum(btseq), 'Q', q_exp, 'Seconds', elapsed_time, ...
    'Converged', gradfk_norm <= tolgrad, 'Flag', string(flag), ...
    'QNote', string(q_note));
end

function print_result(entry, f0, xk)
% Print the current case in the Command Window and test_results.txt
fprintf('\nDimension: n = %d\n', entry.n);
fprintf('Gradient tolerance: %.2e\n', entry.Tolgrad);
fprintf('Maximum iterations: %d\n', entry.Kmax);
if isfinite(entry.Beta)
    fprintf('Hessian correction beta: %.2e\n', entry.Beta);
end
fprintf('Initial f(x): %.10g\n', f0);
fprintf('Final f(x): %.12g\n', entry.F);
fprintf('Final gradient norm: %.5e\n', entry.GradNorm);
fprintf('Iterations: %d / %d\n', entry.Iterations, entry.Kmax);
fprintf('Backtracking reductions: %d\n', entry.Backtracks);
fprintf('Rate of convergence q: %.6g\n', entry.Q);
fprintf('Elapsed time: %.4f s\n', entry.Seconds);
fprintf('Status: %s\n', entry.Flag);
if entry.QNote ~= ""
    fprintf('Rate note: %s\n', entry.QNote);
end
if entry.n == 2
    fprintf('Final point: [%.8f; %.8f]\n', xk(1), xk(2));
end
end

function check_outputs(x0, f, gradf, xk, fk, gradfk_norm, k, xseq, btseq)
% Check basic consistency without requiring convergence
n = length(x0);
assert(k == length(btseq), 'Incorrect backtracking history length')
assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
    'The solver returned non-finite quantities')
assert(abs(fk - f(xk)) <= 1e-8 * (1 + abs(fk)), ...
    'Final objective value does not agree with the final point')
assert(abs(gradfk_norm - norm(gradf(xk))) <= 1e-8 * (1 + gradfk_norm), ...
    'Final gradient norm does not agree with the final point')
if n == 2
    assert(isequal(size(xseq), [2, k]), 'Incorrect 2-D trajectory size')
else
    assert(isempty(xseq), 'The full trajectory must be empty for n > 2')
end
end
