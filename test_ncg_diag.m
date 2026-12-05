% Test Fletcher-Reeves with Backtracking on the diagonal assignment function
% Run all three required dimensions using exact derivatives

clear; clc;
addpath('src');  % access the MATLAB functions inside src

p = 4;  % assigned parameter from the team's student IDs
dimensions = [2, 1000, 100000];  % dimensions required by the assignment
kmax_values = [500, 5000, 10000];  % maximum iterations for each dimension
tolgrad_values = [1e-6, 1e-6, 1e-3];  % gradient tolerances for each dimension

c1 = 1e-4;  % Armijo sufficient-decrease parameter
rho = 0.5;  % reduce the step length by half when Armijo fails
btmax = 50;  % maximum backtracking reductions
alpha0 = 1;  % initial step length for each line search
type = "FR";  % Fletcher-Reeves method

f = @(x) f_diag(x, p);  % objective function with p fixed
Gradf = @(x) gradf_diag(x, p);  % exact gradient with p fixed

nTests = numel(dimensions);  % number of configurations to test

iterations = zeros(nTests, 1);  % accepted iterations for each run
final_f = zeros(nTests, 1);  % final objective values
final_grad = zeros(nTests, 1);  % final gradient norms
total_bt = zeros(nTests, 1);  % total backtracking reductions
elapsed_times = zeros(nTests, 1);  % execution times
status = strings(nTests, 1);  % convergence status of each run

for t = 1:nTests

    n = dimensions(t);  % select the current problem dimension
    kmax = kmax_values(t);  % select the corresponding iteration limit
    tolgrad = tolgrad_values(t);  % select the corresponding tolerance
    x0 = ones(n, 1);  % prescribed starting point x^(0) = (1, ..., 1)

    f0 = f(x0);  % initial objective value
    g0_norm = norm(Gradf(x0));  % initial gradient norm

    tic;  % start measuring execution time
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        ncg_backtrack_sofia(x0, f, Gradf, kmax, tolgrad, ...
                           c1, rho, btmax, type, alpha0);
    elapsed = toc;  % execution time in seconds

    iterations(t) = k;
    final_f(t) = fk;
    final_grad(t) = gradfk_norm;
    total_bt(t) = sum(btseq);
    elapsed_times(t) = elapsed;

    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Backtracking stopped";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Fletcher-Reeves with Backtracking\n');
    fprintf('Dimension: n = %d, parameter: p = %d\n', n, p);
    fprintf('Gradient tolerance: %.1e\n', tolgrad);
    fprintf('Maximum iterations: %d\n', kmax);
    fprintf('Initial f(x): %.10g\n', f0);
    fprintf('Final f(x):   %.10g\n', fk);
    fprintf('Initial gradient norm: %.3e\n', g0_norm);
    fprintf('Final gradient norm:   %.3e\n', gradfk_norm);
    fprintf('Iterations: %d / %d\n', k, kmax);
    fprintf('Total backtracking reductions: %d\n', total_bt(t));
    fprintf('Elapsed time: %.4f s\n', elapsed);
    fprintf('Status: %s\n', char(status(t)));

    if n == 2
        fprintf('Final point: x = [%.8f; %.8f]\n', xk(1), xk(2));
    end

    % Check that the solver returned consistent numerical results
    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
        'The solver returned non-finite values');
    assert(numel(btseq) == k, ...
        'The Backtracking history has unexpected length');
    assert(abs(fk - f(xk)) < 1e-10 * max(1, abs(fk)), ...
        'The returned function value does not match the final point');
    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), ...
        'The final objective value increased');

    if ~isempty(xseq)
        assert(size(xseq, 1) == n && size(xseq, 2) == k, ...
            'The stored iterate sequence has unexpected dimensions');

        fvals = zeros(1, k + 1);  % objective values along the saved trajectory
        fvals(1) = f0;  % include the starting point

        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));  % evaluate each accepted iterate
        end

        assert(all(diff(fvals) <= 1e-10 * max(1, abs(f0))), ...
            'The objective increased along an accepted step');
    end

    disp('Output checks passed');

    if status(t) ~= "Converged"
        warning('The method did not reach the gradient tolerance for n = %d', n);
    end
end