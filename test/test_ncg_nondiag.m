% TEST --- NONLINEAR CG (POLAK-RIBIERE) - Problem 79 (q = 8)
% EXACT DERIVATIVES w/ x0 = -ones(n, 1)

clear; clc;
addpath('../src'); % access the MATLAB functions inside src

dimensions = [2, 10^3, 10^5]; % dimensions required by the assignment
kmax_values = [500, 5000, 10000]; % maximum iterations for each dimension
tolgrad_values = [1e-6, 1e-6, 1e-6]; % gradient tolerances for each dimension

c1 = 1e-4; % Armijo sufficient-decrease parameter
rho = 0.5; % reduce the step length by half when Armijo fails
btmax = 35; % maximum backtracking reductions (keeps rho^btmax >> eps_mach)
alpha0 = 1; % initial step length for each line search
type = "PR"; % Polak-Ribiere method for Problem 79

f = @(x) f_nondiag(x); % objective function
gradf = @(x) gradf_nondiag(x); % exact gradient

nTests = numel(dimensions);
iterations = zeros(nTests, 1);
final_f = zeros(nTests, 1);
final_grad = zeros(nTests, 1);
total_bt = zeros(nTests, 1);
exp_rates = NaN(nTests, 1);
elapsed_times = zeros(nTests, 1);
status = strings(nTests, 1);
x_hat_ncg = cell(nTests, 1);
q_history = cell(nTests, 1); % store full sequence of convergence rate estimates

for t = 1:nTests
    n = dimensions(t);
    kmax = kmax_values(t);
    tolgrad = tolgrad_values(t);
    x0 = -ones(n, 1);  % prescribed starting point for Problem 79: x^(0) = (-1, ..., -1)

    f0 = f(x0);
    g0_norm = norm(gradf(x0));

    tic;  % start measuring execution time
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        ncg_backtrack_matteo(x0, f, gradf, kmax, tolgrad, ...
                      c1, rho, btmax, type, alpha0);
    elapsed = toc;  % execution time

    iterations(t) = k;
    final_f(t) = fk;
    final_grad(t) = gradfk_norm;
    total_bt(t) = sum(btseq);
    elapsed_times(t) = elapsed;
    x_hat_ncg{t} = xk;

    % Compute experimental order of convergence
    % Compute experimental order of convergence (RAM-safe at n = 1e5)
    if k >= 3
        enorms = zeros(1, k);
        enorms(1) = norm(xseq(:, 1) - x0);
        for j = 2:k
            enorms(j) = norm(xseq(:, j) - xseq(:, j - 1));
        end

        ratios = enorms(2:end) ./ enorms(1:end-1);
        qseq = log(ratios(2:end)) ./ log(ratios(1:end-1));
        q_history{t} = qseq;

        q_valid = qseq(isfinite(qseq) & isreal(qseq));
        if ~isempty(q_valid)
            exp_rates(t) = q_valid(end);
        end
    end

    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Backtracking stopped";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Polak-Ribiere NCG with Backtracking (Problem 79)\n');
    fprintf('Dimension: n = %d\n', n);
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

    % Check that the solver returned consistent numerical results
    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
        'The solver returned non-finite values');
    assert(numel(btseq) == k, ...
        'The Backtracking history has unexpected length');
    assert(abs(fk - f(xk)) <= 1e-10 * max(1, abs(fk)), ...
        'The returned function value does not match the final point');
    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), ...
        'The final objective value increased');

    if ~isempty(xseq)
        assert(size(xseq, 1) == n && size(xseq, 2) == k, ...
            'The stored iterate sequence has unexpected dimensions');

        fvals = zeros(1, k + 1);
        fvals(1) = f0;
        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));
        end
        assert(all(diff(fvals) <= 1e-10 * max(1, abs(f0))), ...
            'The objective increased along an accepted step');
    end

    disp('Output checks passed');

    if status(t) ~= "Converged"
        warning('The method did not reach the gradient tolerance for n = %d (%s)', n, status(t));
    end
end

%% ABOUT CONVERGENCE RATE

% Plot how "q" oscillates
plot(1:length(q_history{1}), q_history{1})
hold on
plot(1:length(q_history{2}), q_history{2})
hold on
plot(1:length(q_history{3}), q_history{3})
