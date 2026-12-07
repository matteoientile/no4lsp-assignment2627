% Test Fletcher-Reeves with Backtracking on the diagonal assignment function
% Run all three required dimensions using exact derivatives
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

p = 4;  % assigned parameter from the team's student IDs
dimensions = [2, 10^3, 10^5];  % dimensions required by the assignment
kmax_values = [500, 5000, 10000];  % maximum iterations for each dimension
tolgrad_values = [1e-6, 2e-5, 1e-2];  % gradient tolerances for each dimension

c1 = 1e-4;  % Armijo sufficient-decrease parameter
rho = 0.5;  % reduce the step length by half when Armijo fails
btmax = 50;  % maximum backtracking reductions
alpha0 = 1;  % initial step length for each line search
type = "FR";  % Fletcher-Reeves method for Appendix A.2

% Define the objective function and its exact gradient
f = @(x) f_diag(x, p);
gradf = @(x) gradf_diag(x, p);

%% Print header and setting (matching teammate's format)

fprintf('TEST --- NONLINEAR CONJUGATE GRADIENT METHOD - Appendix A.2 (p = %d, diagonal Hessian)\n\n', p);
fprintf('SETTING:\n\n');
fprintf('dimensions = [%d, %d, %d]; %% dimensions required by the assignment\n', dimensions);
fprintf('kmax_values = [%d, %d, %d]; %% maximum iterations for each dimension\n', kmax_values);
fprintf('tolgrad_values = [%.1e, %.1e, %.1e]; %% gradient tolerances for each dimension\n\n', tolgrad_values);
fprintf('c1 = %.1e; %% Armijo sufficient-decrease parameter\n', c1);
fprintf('rho = %.2g; %% reduce the step length by half when Armijo fails\n', rho);
fprintf('btmax = %d; %% maximum backtracking reductions\n', btmax);
fprintf('alpha0 = %.2g; %% initial step length for each line search\n', alpha0);
fprintf('type = "%s"; %% Fletcher-Reeves method for Appendix A.2\n', type);

%% Initialize result arrays

nTests = numel(dimensions);

iterations = zeros(nTests, 1);
final_f = zeros(nTests, 1);
final_grad = zeros(nTests, 1);
objective_gaps = zeros(nTests, 1);
total_bt = zeros(nTests, 1);
exp_rates = nan(nTests, 1);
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

    % Store the results
    iterations(t) = k;
    final_f(t) = fk;
    final_grad(t) = gradfk_norm;
    objective_gaps(t) = fk - f_min_exact;
    total_bt(t) = sum(btseq);
    exp_rates(t) = q_exp;
    elapsed_times(t) = elapsed;

    % Determine the termination status
    if gradfk_norm <= tolgrad
        status(t) = "Converged";
    elseif k == kmax
        status(t) = "Max iterations";
    else
        status(t) = "Backtracking stopped";
    end

    % Display the results
    fprintf('\n====================================================\n');
    fprintf('Method: Fletcher-Reeves NCG with Backtracking (Appendix A.2, p = %d)\n', p);
    fprintf('Dimension: n = %d\n', n);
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

    % Check the output consistency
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

diary off;  % close the results .txt file