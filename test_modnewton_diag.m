% Modified Newton with Backtracking - diagonal assignment function
% Exact derivatives and prescribed starting point

clear; clc;
addpath('src');  % include the optimization functions

p = 4;  % assigned parameter from the student IDs
dimensions = [2, 1000, 100000];  % required problem dimensions
kmax_values = [100, 100, 100];  % iteration limits
tolgrad_values = [1e-6, 1e-6, 1e-6];  % gradient stopping tolerances
beta_values = [1, 1e-3, 1e-3];  % Hessian correction thresholds

c1 = 1e-4;  % Armijo parameter
rho = 0.5;  % backtracking reduction factor
btmax = 50;  % maximum backtracking reductions
bkmax = 50;  % maximum attempts to obtain a positive definite Hessian

f = @(x) f_diag(x, p);  % objective function
Gradf = @(x) gradf_diag(x, p);  % exact gradient
Hessf = @(x) hessf_diag(x, p);  % exact Hessian

nTests = numel(dimensions);  % number of experimental configurations
iterations = zeros(nTests, 1);  % iterations completed
final_f = zeros(nTests, 1);  % final objective values
final_grad = zeros(nTests, 1);  % final gradient norms
total_bt = zeros(nTests, 1);  % total backtracking reductions
elapsed_times = zeros(nTests, 1);  % execution times
status = strings(nTests, 1);  % convergence status

for t = 1:nTests
    n = dimensions(t);  % current dimension
    kmax = kmax_values(t);  % current iteration limit
    tolgrad = tolgrad_values(t);  % current stopping tolerance
    beta = beta_values(t);  % current Hessian correction threshold
    x0 = ones(n, 1);  % prescribed starting point x0 = (1,...,1)

    f0 = f(x0);  % starting objective value
    g0_norm = norm(Gradf(x0));  % starting gradient norm

    tic;  % time the optimization method
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        modnewton_backtrack_sofia(x0, f, Gradf, Hessf, kmax, tolgrad, ...
                                 c1, rho, btmax, bkmax, beta);
    elapsed = toc;

    iterations(t) = k;  % save the number of iterations
    final_f(t) = fk;  % save the final function value
    final_grad(t) = gradfk_norm;  % save the final gradient norm
    total_bt(t) = sum(btseq);  % sum the backtracking reductions
    elapsed_times(t) = elapsed;  % save the execution time

    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Stopped early";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Modified Newton with Backtracking\n');
    fprintf('Dimension: n = %d, parameter: p = %d\n', n, p);
    fprintf('Hessian correction beta: %.1e\n', beta);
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

    % Basic consistency checks on the returned solution
    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
        'The solver returned non-finite values');
    assert(numel(btseq) == k, ...
        'Unexpected backtracking history length');
    assert(abs(fk - f(xk)) <= 1e-10 * max(1, abs(fk)), ...
        'The returned objective value does not match the final point');
    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), ...
        'The final objective value increased');

    if ~isempty(xseq)
        assert(size(xseq, 1) == n && size(xseq, 2) == k, ...
            'Unexpected stored trajectory dimensions');

        fvals = zeros(1, k + 1);  % function values along the saved path
        fvals(1) = f0;  % starting function value

        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));  % function value at each accepted iterate
        end

        assert(all(diff(fvals) <= 1e-10 * max(1, abs(f0))), ...
            'The objective increased along an accepted step');
    end

    fprintf('Output checks passed\n');

    if status(t) ~= "Converged"
        warning('Modified Newton did not reach the tolerance for n = %d', n);
    end
end