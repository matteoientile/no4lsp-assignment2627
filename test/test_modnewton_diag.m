% Test Modified Newton on Appendix A.2 with exact derivatives.
% Both test scripts keep their results in diag_runs for use in Point 5.
[testFolder, scriptName] = fileparts(mfilename('fullpath'));
diag_runs.Newton = run_tests(fileparts(testFolder), scriptName);

% For each dimension, choose the converged run with the lowest gradient norm.
% Until a method converges, its dimension has no candidate minimizer.
methods = fieldnames(diag_runs);
x_hat_diag = cell(1, numel(diag_runs.Newton));
for t = 1:numel(x_hat_diag)
    best_grad = Inf;
    for j = 1:numel(methods)
        candidate = diag_runs.(methods{j})(t);
        if candidate.status == "Converged" && candidate.grad_norm < best_grad
            x_hat_diag{t} = candidate.xk;
            best_grad = candidate.grad_norm;
        end
    end
end

function results = run_tests(projectFolder, scriptName)
addpath(fullfile(projectFolder, 'src'));
resultsFolder = fullfile(projectFolder, 'test_results');
if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

% Start a fresh log. The local cleanup object closes it on return or error.
resultFile = fullfile(resultsFolder, [scriptName, '.txt']);
if isfile(resultFile)
    delete(resultFile);
end
diary(resultFile);
diaryCleanup = onCleanup(@() diary('off'));

%% Experiment settings
p = 4;  % Appendix A.2 parameter
dimensions = [2, 10^3, 10^5];  % required problem dimensions
kmax_values = [100, 100, 100];  % iteration limits
tolgrad_values = [1e-6, 1e-6, 1e-6];  % gradient stopping tolerances
beta_values = [1, 1e-3, 1e-3];  % minimum shifted curvatures when correction is active

c1 = 1e-4;  % Armijo parameter
rho = 0.5;  % backtracking reduction factor
btmax = 50;  % maximum backtracking reductions
bkmax = 50;  % maximum Cholesky attempts in the general branch
alpha0 = 1;  % initial step length for Newton's method

f = @(x) f_diag(x, p);  % objective function
gradf = @(x) gradf_diag(x, p);  % exact gradient
Hessf = @(x) hessf_diag(x, p);  % exact Hessian

fprintf('TEST --- MODIFIED NEWTON METHOD - Appendix A.2 (p = %d, diagonal Hessian)\n\n', p);
fprintf('SETTING:\n\n');
fprintf('dimensions = [%d, %d, %d]; %% dimensions required by the assignment\n', dimensions);
fprintf('kmax_values = [%d, %d, %d]; %% maximum iterations for each dimension\n', kmax_values);
fprintf('tolgrad_values = [%.1e, %.1e, %.1e]; %% gradient tolerances for each dimension\n', tolgrad_values);
fprintf('beta_values = [%.1e, %.1e, %.1e]; %% shift parameters\n\n', beta_values);
fprintf('c1 = %.1e; %% Armijo sufficient-decrease parameter\n', c1);
fprintf('rho = %.2g; %% reduce the step length by half when Armijo fails\n', rho);
fprintf('btmax = %d; %% maximum backtracking reductions\n', btmax);
fprintf('bkmax = %d; %% maximum Cholesky attempts (general branch)\n', bkmax);
fprintf('alpha0 = %.2g; %% initial step length for Newton''s method\n', alpha0);

%% Exact derivatives at the prescribed starting point
results = struct('n', num2cell(dimensions));  % one result per dimension
for t = 1:numel(dimensions)
    n = dimensions(t);
    kmax = kmax_values(t);
    tolgrad = tolgrad_values(t);
    beta = beta_values(t);

    x0 = ones(n, 1);
    f0 = f(x0);
    g0_norm = norm(gradf(x0));

    % The minimum of term i is i - hypot(i,a_i). Rationalize this
    % difference to avoid subtracting nearly equal numbers.
    idx = (1:n)';
    gamma = gamma_diag(idx, p);
    sine_coeff = 2 * gamma;
    sine_coeff(n) = -(n - 1) * gamma(n);
    f_min_exact = sum(-(sine_coeff.^2) ./ (hypot(idx, sine_coeff) + idx));

    tic;
    [xk, fk, gradfk_norm, k, xseq, btseq, q_exp, q_note] = ...
        modnewton_backtrack_sofia(x0, f, gradf, Hessf, kmax, tolgrad, ...
                                  c1, rho, btmax, bkmax, beta);
    elapsed = toc;
    objective_gap = fk - f_min_exact;

    if gradfk_norm <= tolgrad
        status = "Converged";
    elseif k == kmax
        status = "Max iterations";
    else
        status = "Stopped early";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Modified Newton with Backtracking (Appendix A.2, p = %d)\n', p);
    fprintf('Dimension: n = %d\n', n);
    fprintf('Hessian correction beta: %.1e\n', beta);
    fprintf('Gradient tolerance: %.1e\n', tolgrad);
    fprintf('Maximum iterations: %d\n', kmax);
    fprintf('Initial f(x): %.10f\n', f0);
    fprintf('Final f(x):   %.10f\n', fk);
    fprintf('Objective gap f(x) - f_min: %.3e\n', objective_gap);
    fprintf('Initial gradient norm: %.3e\n', g0_norm);
    fprintf('Final gradient norm:   %.3e\n', gradfk_norm);
    fprintf('Iterations: %d / %d\n', k, kmax);
    fprintf('Total backtracking reductions: %d\n', sum(btseq));
    if isnan(q_exp)
        fprintf('Exp. convergence rate q: N/A (%s)\n', q_note);
    else
        fprintf('Exp. convergence rate q: %.4f\n', q_exp);
    end
    fprintf('Elapsed time: %.4f s\n', elapsed);
    fprintf('Status: %s\n', status);

    if n == 2
        fprintf('Final point: x = [%.8f; %.8f]\n', xk(1), xk(2));
    end

    % Check the returned values against the objective and its analytic minimum.
    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
           'The solver returned non-finite values');
    assert(numel(btseq) == k, 'Unexpected backtracking history length');
    assert(abs(fk - f(xk)) <= 1e-10 * max(1, abs(fk)), 'Inconsistent final objective');
    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), 'The final objective increased');
    assert(objective_gap >= -1e-8 * max(1, abs(f_min_exact)), ...
           'The final objective is below the analytic minimum');

    path_2d = [];
    if n == 2
        path_2d = [x0, xseq];  % the plot includes the starting point
        assert(size(path_2d, 2) == k + 1 && isequal(path_2d(:, end), xk), ...
               'Incomplete two-dimensional path');
        fvals = zeros(1, k + 1);
        for j = 1:(k+1)
            fvals(j) = f(path_2d(:, j));
        end
        assert(all(diff(fvals) <= 1e-10 * max(1, abs(fvals(1:end-1)))), ...
               'The objective increased along an accepted step');
    else
        assert(isempty(xseq), 'Only the two-dimensional plot needs a full path');
    end

    results(t).xk = xk;
    results(t).fk = fk;
    results(t).grad_norm = gradfk_norm;
    results(t).iterations = k;
    results(t).objective_gap = objective_gap;
    results(t).total_bt = sum(btseq);
    results(t).q_exp = q_exp;
    results(t).q_note = q_note;
    results(t).elapsed = elapsed;
    results(t).status = status;
    results(t).path = path_2d;
    fprintf('Output checks passed\n');
    if status ~= "Converged"
        warning('The method did not reach the gradient tolerance for n = %d', n);
    end
end
end
