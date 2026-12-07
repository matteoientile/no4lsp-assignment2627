
% Test Fletcher-Reeves with Backtracking on the diagonal assignment function
% Run all three required dimensions using exact derivatives

clear; clc;
addpath('../src');  % access the MATLAB functions inside src

%% Problem parameters

p = 4;
dimensions = [2, 1000, 100000];

kmax_values = [500, 5000, 10000];
tolgrad_values = [1e-6, 2e-5, 1e-2];

c1 = 1e-4;
rho = 0.5;
btmax = 50;
alpha0 = 1;
type = "FR";

% Define the objective function and its exact gradient
f = @(x) f_diag(x, p);
gradf = @(x) gradf_diag(x, p);

%% Initialize result arrays

nTests = numel(dimensions);

iterations = zeros(nTests, 1);
final_f = zeros(nTests, 1);
final_grad = zeros(nTests, 1);
objective_gaps = zeros(nTests, 1);
total_bt = zeros(nTests, 1);
elapsed_times = zeros(nTests, 1);
status = strings(nTests, 1);

%% Run the tests

for t = 1:nTests

    n = dimensions(t);
    kmax = kmax_values(t);
    tolgrad = tolgrad_values(t);

    % Starting point required by Appendix A.2
    x0 = ones(n, 1);

    % Initial objective function and gradient norm
    f0 = f(x0);
    g0_norm = norm(gradf(x0));

    % Compute the exact global minimum using the separable structure
    idx = (1:n)';
    gamma = gamma_diag(idx, p);

    sine_coeff = 2 * gamma;
    sine_coeff(n) = -(n - 1) * gamma(n);

    f_min_exact = sum(-(sine_coeff.^2) ./ ...
        (hypot(idx, sine_coeff) + idx));

    % Run Fletcher-Reeves with Armijo Backtracking
    tic;
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        ncg_backtrack_sofia(x0, f, gradf, kmax, tolgrad, ...
        c1, rho, btmax, type, alpha0);
    elapsed = toc;

    % Store the results
    iterations(t) = k;
    final_f(t) = fk;
    final_grad(t) = gradfk_norm;
    objective_gaps(t) = fk - f_min_exact;
    total_bt(t) = sum(btseq);
    elapsed_times(t) = elapsed;

    % Determine the termination status
    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Backtracking stopped";
    end

    %% Display the results

    fprintf('\n====================================================\n');
    fprintf('Method: Fletcher-Reeves with Backtracking\n');
    fprintf('Dimension: n = %d, parameter: p = %d\n', n, p);
    fprintf('Gradient tolerance: %.1e\n', tolgrad);
    fprintf('Maximum iterations: %d\n', kmax);
    fprintf('Initial f(x): %.10f\n', f0);
    fprintf('Final f(x):   %.10f\n', fk);
    fprintf('Exact global minimum: %.10f\n', f_min_exact);
    fprintf('Objective gap: %.3e\n', objective_gaps(t));
    fprintf('Initial gradient norm: %.3e\n', g0_norm);
    fprintf('Final gradient norm:   %.3e\n', gradfk_norm);
    fprintf('Iterations: %d / %d\n', k, kmax);
    fprintf('Total backtracking reductions: %d\n', total_bt(t));
    fprintf('Elapsed time: %.4f s\n', elapsed);
    fprintf('Status: %s\n', status(t));

    if n == 2
        fprintf('Final point: x = [%.8f; %.8f]\n', xk(1), xk(2));
    end

    %% Check the output consistency

    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
        'The algorithm returned non-finite values');

    assert(numel(btseq) == k, ...
        'The backtracking sequence has an incorrect length');

    assert(abs(fk - f(xk)) < 1e-10 * max(1, abs(fk)), ...
        'The final objective value is inconsistent');

    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), ...
        'The objective function increased');

    assert(objective_gaps(t) >= -1e-8 * max(1, abs(f_min_exact)), ...
        'The final objective value is below the exact global minimum');

    % Check the saved optimization trajectory when available
    if ~isempty(xseq)

        assert(size(xseq, 1) == n && size(xseq, 2) == k, ...
            'The optimization trajectory has incorrect dimensions');

        fvals = zeros(1, k + 1);
        fvals(1) = f0;

        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));
        end

        % Check that the objective function is non-increasing
        monotonicity_tol = 1e-10 .* max(1, abs(fvals(1:end-1)));

        assert(all(diff(fvals) <= monotonicity_tol), ...
            'The objective function increased along the trajectory');

        assert(abs(fvals(end) - fk) < 1e-10 * max(1, abs(fk)), ...
            'The final trajectory point does not match the returned solution');
    end

    fprintf('Output checks passed\n');

    if status(t) ~= "Converged"
        warning('The method did not reach the gradient tolerance for n = %d', n);
    end

end

