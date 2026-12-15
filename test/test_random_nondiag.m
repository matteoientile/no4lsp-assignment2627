function results = test_random_nondiag()
% Random starting-point tests for Problem 79 (q = 8, sparse non-diagonal Hessian), Point 5
% Solver parameters and FD steps are unchanged from Points 3 and 4

testFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(testFolder);
sourceFolder = fullfile(projectFolder, 'src');
resultsFolder = fullfile(projectFolder, 'test_results');

if ~isfolder(sourceFolder)
    error('Source folder not found: %s', sourceFolder)
end
addpath(sourceFolder);
if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

required = {'f_nondiag', 'gradf_nondiag', 'hessf_nondiag', ...
    'gradf_nondiag_fd', 'hessf_nondiag_fd', ...
    'ncg_backtrack', 'modnewton_backtrack', 'rate_of_convergence'};
for j = 1:length(required)
    assert(exist(required{j}, 'file') > 0, 'Missing function: %s', required{j})
end

% Same parameters as the previous tests 
dimensions = [2, 10^3, 10^5];
kmax_ncg = [500, 5000, 10000];
tolgrad_ncg = [1e-6, 1e-6, 1e-6];
beta_nondiag = [1e-3, 1e-3, 1e-3];
kmax_newton = 100;
tolgrad_newton = 1e-6;
c1 = 1e-4;
rho = 0.5;
alpha0 = 1;
btmax = 35;
bkmax = 50;

% Best FD step sizes selected in Point 4 (Table 4)
hHess_case3 = [1e-8, 1e-8, 1e-8]; % Modified Newton: true grad, FD Hess
hGrad_case4 = [1e-12, 1e-12, 1e-12];% Modified Newton: FD grad, FD Hess
hHess_case4 = [1e-4, 1e-4, 1e-4]; % Modified Newton: FD grad, FD Hess
hGrad_case5 = [1e-8, 1e-12, 1e-8]; % NCG-PR: FD grad

seed = 357948;  % minimum Student ID in the team

% one random perturbed starting point per dimension
rng(seed, 'twister'); %twister algorithm, specified for clarity (although it is the predefined choice by MATLAB)

resultsFile = fullfile(resultsFolder, 'random_nondiag_results.txt');
if isfile(resultsFile)
    delete(resultsFile);
end
diary(resultsFile);
diary on
cleanup = onCleanup(@() diary('off'));

fprintf('RANDOM STARTING POINTS - PROBLEM 79 (q = 8, SPARSE NON-DIAGONAL HESSIAN)\n');
fprintf('Seed: %d\n', seed);
fprintf('Five distinct runs per dimension\n');

run_results = struct('Method', {}, 'n', {}, 'Gradient', {}, ...
    'Hessian', {}, 'hGrad', {}, 'hHess', {}, 'Tolgrad', {}, ...
    'F', {}, 'GradNorm', {}, 'ExactGradNorm', {}, 'Iterations', {}, ...
    'Kmax', {}, 'Backtracks', {}, 'Q', {}, 'Seconds', {}, ...
    'Converged', {}, 'Flag', {}, 'QNote', {}, 'Sigma', {}, 'StartDist', {});
row = 0;

for t = 1:length(dimensions)
    n = dimensions(t);
    xbar = -ones(n, 1);
    f = @(x) f_nondiag(x);
    grad_exact = @(x) gradf_nondiag(x);
    hess_exact = @(x) hessf_nondiag(x);

    % Modified Newton gave the lowest final gradient norm in Point 3
    [xhat, ~, ~, ~, ~, ~, ~, ~, ref_flag] = ...
        modnewton_backtrack(xbar, f, grad_exact, hess_exact, ...
        kmax_newton, tolgrad_newton, c1, rho, btmax, bkmax, beta_nondiag(t));
    if string(ref_flag) ~= "Gradient tolerance satisfied"
        error('Reference minimizer unavailable for n = %d', n)
    end

    % Verify that the reference point satisfies the gradient tolerance
    assert(norm(grad_exact(xhat)) <= tolgrad_newton, ...
        'Reference point does not satisfy the gradient tolerance')

    % Generate the random point using the assignment covariance
    sigma = sqrt(norm(xbar - xhat) / 3);
    xtilde = xbar + sigma * randn(n, 1);

    fprintf('\n============================================================\n');
    fprintf('Dimension: n = %d\n', n);
    fprintf('Reference gradient norm: %.5e\n', norm(grad_exact(xhat)));
    fprintf('Distance ||xbar-xhat||: %.6e\n', norm(xbar - xhat));
    fprintf('Noise standard deviation: %.6e\n', sigma);
    fprintf('Distance ||xtilde-xbar||: %.6e\n', norm(xtilde - xbar));
    if n == 2
        fprintf('Perturbed starting point: [%.10f; %.10f]\n', xtilde(1), xtilde(2));
    end
    fprintf('============================================================\n');

    settings = struct('kmax_ncg', kmax_ncg(t), ...
        'tolgrad_ncg', tolgrad_ncg(t), 'beta', beta_nondiag(t), ...
        'kmax_newton', kmax_newton, 'tolgrad_newton', tolgrad_newton, ...
        'c1', c1, 'rho', rho, 'alpha0', alpha0, ...
        'btmax', btmax, 'bkmax', bkmax, ...
        'hHess_case3', hHess_case3(t), ...
        'hGrad_case4', hGrad_case4(t), ...
        'hHess_case4', hHess_case4(t), ...
        'hGrad_case5', hGrad_case5(t));

    % Five distinct derivative configurations for each dimension
    for caseId = 1:5
        entry = run_case(caseId, xtilde, f, grad_exact, hess_exact, settings);
        entry.Sigma = sigma;
        entry.StartDist = norm(xtilde - xbar);

        row = row + 1;
        run_results(row) = entry;
        print_result(entry);
    end
end

results = struct2table(run_results);
fprintf('\n============================================================\n');
fprintf('TOTAL RUNS: %d\n', height(results));
fprintf('GRADIENT CHECKS PASSED: %d\n', sum(results.Converged));
fprintf('NCG with exact gradient is executed only once per dimension.\n');

diary off
fprintf('\nResults saved in %s\n', resultsFile);
end

function entry = run_case(caseId, x0, f, grad_exact, hess_exact, settings)
% Select the derivative functions without changing the optimization methods

method = "Modified Newton";
grad_type = "true";
hess_type = "true";
hg = NaN;
hh = NaN;

switch caseId
    case 1
        gradf = grad_exact;
        Hessf = hess_exact;
    case 2
        method = "NCG (Polak-Ribiere)";
        gradf = grad_exact;
        hess_type = "--";
    case 3
        gradf = grad_exact;
        hh = settings.hHess_case3;
        Hessf = @(x) hessf_nondiag_fd(x, hh, grad_exact);
        hess_type = "FD";
    case 4
        hg = settings.hGrad_case4;
        hh = settings.hHess_case4;
        gradf = @(x) gradf_nondiag_fd(x, hg);
        Hessf = @(x) hessf_nondiag_fd(x, hh);
        grad_type = "FD";
        hess_type = "FD";
    case 5
        method = "NCG (Polak-Ribiere)";
        hg = settings.hGrad_case5;
        gradf = @(x) gradf_nondiag_fd(x, hg);
        grad_type = "FD";
        hess_type = "--";
    otherwise
        error('Invalid derivative configuration')
end

if caseId == 2 || caseId == 5
    kmax = settings.kmax_ncg;
    tolgrad = settings.tolgrad_ncg;
    tic
    [xk, fk, gradnorm, k, ~, btseq, q, q_note, flag] = ...
        ncg_backtrack(x0, f, gradf, kmax, tolgrad, ...
        settings.c1, settings.rho, settings.btmax, "PR", settings.alpha0);
    elapsed = toc;
else
    kmax = settings.kmax_newton;
    tolgrad = settings.tolgrad_newton;
    tic
    [xk, fk, gradnorm, k, ~, btseq, q, q_note, flag] = ...
        modnewton_backtrack(x0, f, gradf, Hessf, ...
        kmax, tolgrad, settings.c1, settings.rho, ...
        settings.btmax, settings.bkmax, settings.beta);
    elapsed = toc;
end

% The exact gradient is checked only after the solver has stopped
exact_gradnorm = norm(grad_exact(xk));
converged = isfinite(fk) && isfinite(gradnorm) && ...
    isfinite(exact_gradnorm) && gradnorm <= tolgrad && ...
    exact_gradnorm <= tolgrad && string(flag) == "Gradient tolerance satisfied";

entry = struct('Method', method, 'n', numel(x0), ...
    'Gradient', grad_type, 'Hessian', hess_type, ...
    'hGrad', hg, 'hHess', hh, 'Tolgrad', tolgrad, ...
    'F', fk, 'GradNorm', gradnorm, 'ExactGradNorm', exact_gradnorm, ...
    'Iterations', k, 'Kmax', kmax, 'Backtracks', sum(btseq), ...
    'Q', q, 'Seconds', elapsed, 'Converged', converged, ...
    'Flag', string(flag), 'QNote', string(q_note), ...
    'Sigma', NaN, 'StartDist', NaN);
end

function print_result(entry)
% Print the quantities needed for the experimental report
fprintf('\nMethod: %s | grad: %s | Hessian: %s\n', ...
    entry.Method, entry.Gradient, entry.Hessian);
if isfinite(entry.hGrad)
    fprintf('hGrad: %.0e\n', entry.hGrad);
end
if isfinite(entry.hHess)
    fprintf('hHess: %.0e\n', entry.hHess);
end
fprintf('Gradient tolerance: %.2e\n', entry.Tolgrad);
fprintf('Final f(x): %.12g\n', entry.F);
fprintf('Solver gradient norm: %.5e\n', entry.GradNorm);
fprintf('Exact gradient norm: %.5e\n', entry.ExactGradNorm);
fprintf('Iterations: %d / %d\n', entry.Iterations, entry.Kmax);
fprintf('Backtracking reductions: %d\n', entry.Backtracks);
fprintf('Rate of convergence q: %.6g\n', entry.Q);
fprintf('Elapsed time: %.4f s\n', entry.Seconds);
fprintf('Status: %s\n', entry.Flag);
fprintf('Gradient check passed: %d\n', entry.Converged);
if entry.QNote ~= ""
    fprintf('Rate note: %s\n', entry.QNote);
end
end