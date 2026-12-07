% Test Modified Newton with Backtracking on the diagonal assignment function
% Exact derivatives and prescribed starting point
% Save the output automatically in test_results/<scriptName>.txt

clear; clc;

%% Set the correct project paths

% Get the folder and name of this test file
[testFolder, scriptName] = fileparts(mfilename('fullpath'));

% The project folder is the parent of the test folder
projectFolder = fileparts(testFolder);

% Locate the src folder inside the project folder
srcFolder = fullfile(projectFolder, 'src');

% Check that the src folder exists before adding it to the MATLAB path
if ~isfolder(srcFolder)
    error('The src folder was not found. Expected path: %s', srcFolder);
end

addpath(srcFolder);

% Locate (or create) the test_results folder inside the project folder
resultsFolder = fullfile(projectFolder, 'test_results');
if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

% Save the Command Window output in a .txt file with the same name as this script
resultFile = fullfile(resultsFolder, [scriptName, '.txt']);
if isfile(resultFile)
    delete(resultFile);  % overwrite any previous log instead of appending
end

diary(resultFile);  % start recording output to the .txt file
diaryCleanup = onCleanup(@() diary('off'));  % always close diary, even on error

%% Problem parameters

p = 4;  % assigned parameter from the student IDs
dimensions = [2, 10^3, 10^5];  % required problem dimensions
kmax_values = [100, 100, 100];  % iteration limits
tolgrad_values = [1e-6, 1e-6, 1e-6];  % gradient stopping tolerances
beta_values = [1, 1e-3, 1e-3];  % Hessian correction thresholds

c1 = 1e-4;  % Armijo parameter
rho = 0.5;  % backtracking reduction factor
btmax = 50;  % maximum backtracking reductions
bkmax = 50;  % maximum attempts to obtain a positive definite Hessian
alpha0 = 1;  % initial step length for Newton's method

f = @(x) f_diag(x, p);  % objective function
Gradf = @(x) gradf_diag(x, p);  % exact gradient
Hessf = @(x) hessf_diag(x, p);  % exact Hessian

%% Print header and setting (matching teammate's format)

fprintf('TEST --- MODIFIED NEWTON METHOD - Appendix A.2 (p = %d, diagonal Hessian)\n\n', p);
fprintf('SETTING:\n\n');
fprintf('dimensions = [%d, %d, %d]; %% dimensions required by the assignment\n', dimensions);
fprintf('kmax_values = [%d, %d, %d]; %% maximum iterations for each dimension\n', kmax_values);
fprintf('tolgrad_values = [%.1e, %.1e, %.1e]; %% gradient tolerances for each dimension\n', tolgrad_values);
fprintf('beta_values = [%.1e, %.1e, %.1e]; %% Hessian correction thresholds\n\n', beta_values);
fprintf('c1 = %.1e; %% Armijo sufficient-decrease parameter\n', c1);
fprintf('rho = %.2g; %% reduce the step length by half when Armijo fails\n', rho);
fprintf('btmax = %d; %% maximum backtracking reductions\n', btmax);
fprintf('bkmax = %d; %% maximum Cholesky shift attempts\n', bkmax);
fprintf('alpha0 = %.2g; %% initial step length for Newton''s method\n', alpha0);

%% Initialize result arrays

nTests = numel(dimensions);  % number of experimental configurations
iterations = zeros(nTests, 1);  % iterations completed
final_f = zeros(nTests, 1);  % final objective values
final_grad = zeros(nTests, 1);  % final gradient norms
objective_gaps = zeros(nTests, 1);  % distance from the exact global minimum
total_bt = zeros(nTests, 1);  % total backtracking reductions
exp_rates = nan(nTests, 1);  % experimental convergence rates
elapsed_times = zeros(nTests, 1);  % execution times
status = strings(nTests, 1);  % convergence status

%% Run the tests

for t = 1:nTests
    n = dimensions(t);  % current dimension
    kmax = kmax_values(t);  % current iteration limit
    tolgrad = tolgrad_values(t);  % current stopping tolerance
    beta = beta_values(t);  % current Hessian correction threshold
    x0 = ones(n, 1);  % prescribed starting point x0 = (1,...,1)

    f0 = f(x0);  % starting objective value
    g0_norm = norm(Gradf(x0));  % starting gradient norm

    % Compute the exact global minimum using the separable structure
    idx = (1:n)';
    gamma = gamma_diag(idx, p);
    sine_coeff = 2 * gamma;
    sine_coeff(n) = -(n - 1) * gamma(n);
    f_min_exact = sum(-(sine_coeff.^2) ./ (hypot(idx, sine_coeff) + idx));

    tic;  % time the optimization method
    [xk, fk, gradfk_norm, k, xseq, btseq] = ...
        modnewton_backtrack_sofia(x0, f, Gradf, Hessf, kmax, tolgrad, ...
                                 c1, rho, btmax, bkmax, beta);
    elapsed = toc;

    % Compute the experimental convergence rate q when the trajectory is stored
    q_exp = NaN;
    if ~isempty(xseq) && k >= 3
        full_path = [x0, xseq];  % include x0 to have k + 1 iterates
        s1 = norm(full_path(:, end-2) - full_path(:, end-3));
        s2 = norm(full_path(:, end-1) - full_path(:, end-2));
        s3 = norm(full_path(:, end)   - full_path(:, end-1));
        if s1 > 0 && s2 > 0 && s3 > 0 && s2 ~= s1
            q_exp = log(s3 / s2) / log(s2 / s1);
        end
    end

    iterations(t) = k;  % save the number of iterations
    final_f(t) = fk;  % save the final function value
    final_grad(t) = gradfk_norm;  % save the final gradient norm
    objective_gaps(t) = fk - f_min_exact;  % save the gap from the global minimum
    total_bt(t) = sum(btseq);  % sum the backtracking reductions
    exp_rates(t) = q_exp;  % save the experimental convergence rate
    elapsed_times(t) = elapsed;  % save the execution time

    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Stopped early";
    end

    fprintf('\n====================================================\n');
    fprintf('Method: Modified Newton with Backtracking (Appendix A.2, p = %d)\n', p);
    fprintf('Dimension: n = %d\n', n);
    fprintf('Hessian correction beta: %.1e\n', beta);
    fprintf('Gradient tolerance: %.1e\n', tolgrad);
    fprintf('Maximum iterations: %d\n', kmax);
    fprintf('Initial f(x): %.10f\n', f0);
    fprintf('Final f(x):   %.10f\n', fk);
    fprintf('Initial gradient norm: %.3e\n', g0_norm);
    fprintf('Final gradient norm:   %.3e\n', gradfk_norm);
    fprintf('Iterations: %d / %d\n', k, kmax);
    fprintf('Total backtracking reductions: %d\n', total_bt(t));
    if isnan(q_exp)
        fprintf('Exp. convergence rate q: N/A (trajectory not stored for n > 1000)\n');
    else
        fprintf('Exp. convergence rate q: %.4f\n', q_exp);
    end
    fprintf('Elapsed time: %.4f s\n', elapsed);
    fprintf('Status: %s\n', status(t));

    if n == 2
        fprintf('Final point: x = [%.8f; %.8f]\n', xk(1), xk(2));
    end

    % Consistency checks on the returned solution
    assert(all(isfinite(xk)) && isfinite(fk) && isfinite(gradfk_norm), ...
        'The solver returned non-finite values');
    assert(numel(btseq) == k, ...
        'Unexpected backtracking history length');
    assert(abs(fk - f(xk)) <= 1e-10 * max(1, abs(fk)), ...
        'The returned objective value does not match the final point');
    assert(fk <= f0 + 1e-10 * max(1, abs(f0)), ...
        'The final objective value increased');
    assert(objective_gaps(t) >= -1e-8 * max(1, abs(f_min_exact)), ...
        'The final objective value is below the exact global minimum');

    if ~isempty(xseq)
        assert(size(xseq, 1) == n && size(xseq, 2) == k, ...
            'Unexpected stored trajectory dimensions');

        fvals = zeros(1, k + 1);  % function values along the saved path
        fvals(1) = f0;  % starting function value

        for j = 1:k
            fvals(j + 1) = f(xseq(:, j));  % function value at each accepted iterate
        end

        % Check that the objective function is non-increasing
        monotonicity_tol = 1e-10 .* max(1, abs(fvals(1:end-1)));
        assert(all(diff(fvals) <= monotonicity_tol), ...
            'The objective increased along an accepted step');
        assert(abs(fvals(end) - fk) <= 1e-10 * max(1, abs(fk)), ...
            'The final trajectory point does not match the returned solution');
    end

    fprintf('Output checks passed\n');

    if status(t) ~= "Converged"
        warning('Modified Newton did not reach the tolerance for n = %d', n);
    end
end

diary off;  % close the results .txt file