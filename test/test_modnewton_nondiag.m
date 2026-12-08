% TEST --- MODIFIED NEWTON METHOD - Problem 79 (q = 8, sparse non-diag Hessian)
% EXACT DERIVATIVES w/ x0 = - ones(n)

clear; clc;
addpath("../src") % recall functions

dimensions = [2, 10^3, 10^5]; %dimensions to test
kmax_values = [100, 100, 100]; % iteration limits
tolgrad_values = [1e-6, 1e-6, 1e-6]; % gradient stopping tolerances
beta_values = [1e-3, 1e-3, 1e-3]; % Hessian correction thresholds (Alg. 3.3)

c1 = 1e-4; % Armijo parameter
rho = 0.5; % backtracking reduction factor
btmax = 35; % max backtracking reductions (keeps rho^btmax >> eps_mach)
bkmax = 50; % max attempts to obtain a positive definite Bk

% function handles
f = @(x) f_nondiag(x);
gradf = @(x) gradf_nondiag(x);
Hessf = @(x) hessf_nondiag(x);

% initialize
nTests = numel(dimensions); % number of configurations
iterations = zeros(nTests, 1); % keep track of n° iterations
final_f = zeros(nTests, 1); % f values at last iter
final_grad = zeros(nTests, 1); % ||gradf|| values at last iter
total_bt = zeros(nTests, 1); % number of backtracking inner loops
exp_rates = NaN(nTests, 1); % keep track of convergence order
elapsed_times = zeros(nTests, 1); % execution times
status = strings(nTests, 1); % convergence status
x_hat = cell(nTests, 1);  % store exact-derivative minimizers for Task 5

for t = 1:nTests
    n = dimensions(t);  % current dimension
    kmax = kmax_values(t);  % current iteration limit
    tolgrad = tolgrad_values(t);  % current stopping tolerance
    beta = beta_values(t);  % current Hessian correction threshold
    x0 = -ones(n, 1);  % prescribed starting point for Problem 79: x0 = (-1,...,-1)

    f0 = f(x0);  % starting objective value
    g0_norm = norm(gradf(x0));  % starting gradient norm

    tic;  % time the optimization method
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        modnewton_backtrack_matteo(x0, f, gradf, Hessf, kmax,...
        tolgrad, c1, rho, btmax, bkmax, beta);

    elapsed = toc;

    iterations(t) = k;  % save the number of iterations
    final_f(t) = fk;  % save the final function value
    final_grad(t) = gradfk_norm;  % save the final gradient norm
    total_bt(t) = sum(btseq);  % sum the backtracking reductions
    elapsed_times(t) = elapsed;  % save the execution time
    x_hat{t} = xk; % save minimizer

    % Compute experimental order of convergence
    X_all = [x0, xseq]; % include the starting point
    if size(X_all, 2) >= 4 % a single scalar estimate depends on 4 consecutive iterates
        qseq = expconv_xk(X_all(:, end-3:end)); % uses only last 4 iterates (better memory allocation)
        q_valid = qseq(isfinite(qseq) & isreal(qseq)); % avoid log(something \approx 0) --> -inf
        if ~isempty(q_valid) 
            exp_rates(t) = q_valid(end);
        else
            % safeguard in case the last value is \approx 1e-16
            qseq_full = expconv_xk(X_all);
            q_valid = qseq_full(isfinite(qseq_full) & isreal(qseq_full));
            if ~isempty(q_valid)
                exp_rates(t) = q_valid(end);
            end
        end
    end % convergence/termination in k < 3 iterations --> not possible to estimate the rate, keep NaN as initialized

    

    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Stopped early";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Modified Newton with Backtracking (Problem 79)\n');
    fprintf('Dimension: n = %d\n', n);
    fprintf('Hessian correction beta: %.1e\n', beta);
    fprintf('Gradient tolerance: %.1e\n', tolgrad);
    fprintf('Maximum iterations: %d\n', kmax);
    fprintf('Initial f(x): %.10g\n', f0);
    fprintf('Final f(x):   %.10g\n', fk);
    fprintf('Initial gradient norm: %.3e\n', g0_norm);
    fprintf('Final gradient norm:   %.3e\n', gradfk_norm);
    fprintf('Iterations: %d / %d\n', k, kmax);
    fprintf('Total backtracking reductions: %d\n', total_bt(t));
    fprintf('Exp. convergence rate q: %.4f\n', exp_rates(t));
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

        fvals = zeros(1, k + 1);
        fvals(1) = f0;
        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));
        end
        assert(all(diff(fvals) <= 1e-10 * max(1, abs(f0))), ...
            'The objective increased along an accepted step');
    end

    fprintf('Output checks passed\n');

    if status(t) ~= "Converged"
        warning('Modified Newton did not reach the tolerance for n = %d', n);
    end
end