function results = test_fd_nondiag()
% Finite-difference tests for Problem 79 (q = 8, sparse pentadiagonal Hessian)
% Reuses the exact solver parameters from the exact-derivative tests (Table 2)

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

required = {'f_nondiag', 'gradf_nondiag', ...
    'gradf_nondiag_fd', 'hessf_nondiag_fd', ...
    'ncg_backtrack', 'modnewton_backtrack', 'rate_of_convergence'};
for j = 1:length(required)
    assert(exist(required{j}, 'file') > 0, 'Missing function: %s', required{j})
end

% Exact parameters fixed from Table 3
dimensions = [2, 10^3, 10^5];
kmax_ncg = [500, 5000, 10000];
tolgrad_ncg = [1e-6, 1e-6, 1e-6];
beta_values = [1e-3, 1e-3, 1e-3];
kmax_newton = 100;
tolgrad_newton = 1e-6;
c1 = 1e-4;
rho = 0.5;
alpha0 = 1;
btmax = 35;
bkmax = 50;

% Candidate FD steps (large to small to observe truncation vs. cancellation)
h_values = [1e-4, 1e-8, 1e-12];
stop_at_first = false;  % evaluate all candidates to pick the best h for Table 3

resultsFile = fullfile(resultsFolder, 'FD_NonDiag_Results.txt');
if isfile(resultsFile)
    delete(resultsFile);
end
diary(resultsFile);
diary on
cleanup = onCleanup(@() diary('off'));

fprintf('FINITE DIFFERENCES - PROBLEM 79 (q = 8, SPARSE NON-DIAGONAL HESSIAN)\n');
fprintf('Starting points: x0 = -ones(n, 1)\n');
fprintf('Candidate steps: 1e-4, 1e-8, 1e-12\n');
fprintf('Convergence checked also with the exact gradient\n');

run_results = struct('Method', {}, 'n', {}, 'Gradient', {}, ...
    'Hessian', {}, 'hGrad', {}, 'hHess', {}, 'Tolgrad', {}, ...
    'F', {}, 'GradNorm', {}, 'ExactGradNorm', {}, 'Iterations', {}, ...
    'Kmax', {}, 'Backtracks', {}, 'Q', {}, 'Seconds', {}, ...
    'Converged', {}, 'Flag', {}, 'QNote', {});
row = 0;

for t = 1:length(dimensions)
    n = dimensions(t);
    x0 = -ones(n, 1);
    f = @(x) f_nondiag(x);
    gradf_exact = @(x) gradf_nondiag(x);

    fprintf('\n============================================================\n');
    fprintf('Dimension: n = %d\n', n);
    fprintf('============================================================\n');

    % 1. Modified Newton: exact gradient, FD Hessian (Case 1)
    fprintf('\n--- MODIFIED NEWTON: exact gradient, FD Hessian ---\n');
    for j = 1:length(h_values)
        hHess = h_values(j);
        Hessf = @(x) hessf_nondiag_fd(x, hHess, gradf_exact);

        tic
        [xk, fk, gradnorm, k, ~, btseq, q, q_note, flag] = ...
            modnewton_backtrack(x0, f, gradf_exact, Hessf, ...
            kmax_newton, tolgrad_newton, c1, rho, btmax, bkmax, beta_values(t));
        elapsed = toc;

        row = row + 1;
        run_results(row) = make_fd_result('Modified Newton', n, 'true', ...
            'FD', NaN, hHess, tolgrad_newton, kmax_newton, ...
            xk, fk, gradnorm, k, btseq, q, q_note, flag, elapsed, gradf_exact);
        print_fd_result(run_results(row));

        if stop_at_first && run_results(row).Converged
            break
        end
    end

    % 2. Modified Newton: FD gradient, FD Hessian (Case 2: direct 2nd-order FD)
    fprintf('\n--- MODIFIED NEWTON: FD gradient, FD Hessian ---\n');
    found = false;
    for j = 1:length(h_values)
        hHess = h_values(j);
        Hessf = @(x) hessf_nondiag_fd(x, hHess);

        for m = 1:length(h_values)
            hGrad = h_values(m);
            gradf_fd = @(x) gradf_nondiag_fd(x, hGrad);

            tic
            [xk, fk, gradnorm, k, ~, btseq, q, q_note, flag] = ...
                modnewton_backtrack(x0, f, gradf_fd, Hessf, ...
                kmax_newton, tolgrad_newton, c1, rho, btmax, bkmax, beta_values(t));
            elapsed = toc;

            row = row + 1;
            run_results(row) = make_fd_result('Modified Newton', n, 'FD', ...
                'FD', hGrad, hHess, tolgrad_newton, kmax_newton, ...
                xk, fk, gradnorm, k, btseq, q, q_note, flag, elapsed, gradf_exact);
            print_fd_result(run_results(row));

            if stop_at_first && run_results(row).Converged
                found = true;
                break
            end
        end
        if found
            break
        end
    end

    % 3. NCG-PR: FD gradient (Hessian is not used)
    fprintf('\n--- NCG-PR: FD gradient ---\n');
    for j = 1:length(h_values)
        hGrad = h_values(j);
        gradf_fd = @(x) gradf_nondiag_fd(x, hGrad);

        tic
        [xk, fk, gradnorm, k, ~, btseq, q, q_note, flag] = ...
            ncg_backtrack(x0, f, gradf_fd, kmax_ncg(t), tolgrad_ncg(t), ...
            c1, rho, btmax, "PR", alpha0);
        elapsed = toc;

        row = row + 1;
        run_results(row) = make_fd_result('NCG-PR', n, 'FD', ...
            'not used', hGrad, NaN, tolgrad_ncg(t), kmax_ncg(t), ...
            xk, fk, gradnorm, k, btseq, q, q_note, flag, elapsed, gradf_exact);
        print_fd_result(run_results(row));

        if stop_at_first && run_results(row).Converged
            break
        end
    end
end

results = struct2table(run_results);
fprintf('\n============================================================\n');
fprintf('ATTEMPTED RUNS: %d\n', height(results));
fprintf('RUNS SATISFYING BOTH GRADIENT CHECKS: %d\n', sum(results.Converged));
fprintf('NCG with exact gradient is already reported in Point 3.\n');

diary off
fprintf('\nResults saved in %s\n', resultsFile);
end

function entry = make_fd_result(method, n, grad_type, hess_type, hGrad, hHess, ...
    tolgrad, kmax, xk, fk, gradnorm, k, btseq, q, q_note, flag, elapsed, gradf_exact)
% Store the quantities needed for the FD comparison
exact_gradnorm = norm(gradf_exact(xk));
converged = isfinite(fk) && isfinite(gradnorm) && isfinite(exact_gradnorm) && ...
    gradnorm <= tolgrad && exact_gradnorm <= tolgrad;

entry = struct('Method', string(method), 'n', n, ...
    'Gradient', string(grad_type), 'Hessian', string(hess_type), ...
    'hGrad', hGrad, 'hHess', hHess, 'Tolgrad', tolgrad, ...
    'F', fk, 'GradNorm', gradnorm, 'ExactGradNorm', exact_gradnorm, ...
    'Iterations', k, 'Kmax', kmax, 'Backtracks', sum(btseq), ...
    'Q', q, 'Seconds', elapsed, 'Converged', converged, ...
    'Flag', string(flag), 'QNote', string(q_note));
end

function print_fd_result(entry)
% Print the outcome of each FD configuration
fprintf('\nMethod: %s | gradient: %s | Hessian: %s\n', ...
    entry.Method, entry.Gradient, entry.Hessian);
if isfinite(entry.hGrad)
    fprintf('hGrad: %.0e\n', entry.hGrad);
end
if isfinite(entry.hHess)
    fprintf('hHess: %.0e\n', entry.hHess);
end
fprintf('Final f(x): %.12g\n', entry.F);
fprintf('Solver gradient norm: %.5e\n', entry.GradNorm);
fprintf('Exact gradient norm:  %.5e\n', entry.ExactGradNorm);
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