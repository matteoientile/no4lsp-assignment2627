function results = test_ncg_modnewton()
% Test NCG and Modified Newton with exact derivatives
% Use the suggested starting points for both assignment functions

% Locate the source and results folders
testFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(testFolder);
addpath(fullfile(projectFolder, 'src'));

resultsFolder = fullfile(projectFolder, 'test_results');

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end

% Problem dimensions and common backtracking parameters
dimensions = [2, 10^3, 10^5];
c1 = 1e-4;
rho = 0.5;
alpha0 = 1;
bkmax = 50;

% Parameters associated with the three problem dimensions
kmax_ncg = [500, 5000, 10000];
tolgrad_diag = [1e-6, 2e-5, 1e-2];
beta_diag = [1, 1e-3, 1e-3];

row = 0;

for problem = ["Diagonal", "Non-diagonal"]

    % Select the objective function and its exact derivatives
    if problem == "Diagonal"
        p = 4;
        f = @(x) f_diag(x, p);
        gradf = @(x) gradf_diag(x, p);
        Hessf = @(x) hessf_diag(x, p);
        type = "FR";
        btmax = 50;
    else
        f = @f_nondiag;
        gradf = @gradf_nondiag;
        Hessf = @hessf_nondiag;
        type = "PR";
        btmax = 35;
    end

    for method = ["NCG", "Modified Newton"]

        for t = 1:length(dimensions)

            n = dimensions(t);

            % Set the suggested starting point
            if problem == "Diagonal"
                x0 = ones(n, 1);
            else
                x0 = -ones(n, 1);
            end

            f0 = f(x0);
            tolgrad = 1e-6;

            if method == "NCG"

                % Select the NCG parameters for the current dimension
                kmax = kmax_ncg(t);
                beta = NaN;

                if problem == "Diagonal"
                    tolgrad = tolgrad_diag(t);
                end

                methodName = "NCG-" + type;

                tic
                [xk, fk, gradfk_norm, k, xseq, btseq, ...
                    q_exp, q_note, flag] = ncg_backtrack( ...
                    x0, f, gradf, kmax, tolgrad, c1, rho, ...
                    btmax, type, alpha0);
                elapsed_time = toc;

            else

                % Select the Hessian correction parameter
                kmax = 100;
                beta = 1e-3;

                if problem == "Diagonal"
                    beta = beta_diag(t);
                end

                methodName = "Modified Newton";

                tic
                [xk, fk, gradfk_norm, k, xseq, btseq, ...
                    q_exp, q_note, flag] = modnewton_backtrack( ...
                    x0, f, gradf, Hessf, kmax, tolgrad, ...
                    c1, rho, btmax, bkmax, beta);
                elapsed_time = toc;

            end

            % Check the consistency of the returned quantities
            assert(all(isfinite(xk)) && isfinite(fk) ...
                && isfinite(gradfk_norm))

            assert(abs(fk - f(xk)) <= 1e-8 * (1 + abs(fk)))

            assert(abs(gradfk_norm - norm(gradf(xk))) ...
                <= 1e-8 * (1 + gradfk_norm))

            assert(length(btseq) == k)

            % Only two-dimensional problems require the trajectory
            if n == 2
                assert(isequal(size(xseq), [2, k]))
            else
                assert(isempty(xseq))
            end

            % Store one row for each experiment
            row = row + 1;

            runs(row).Problem = problem;
            runs(row).Method = methodName;
            runs(row).n = n;
            runs(row).Kmax = kmax;
            runs(row).Tolgrad = tolgrad;
            runs(row).Beta = beta;
            runs(row).InitialF = f0;
            runs(row).F = fk;
            runs(row).GradNorm = gradfk_norm;
            runs(row).Iterations = k;
            runs(row).Backtracks = sum(btseq);
            runs(row).Q = q_exp;
            runs(row).Seconds = elapsed_time;
            runs(row).Converged = gradfk_norm <= tolgrad;
            runs(row).Flag = flag;
            runs(row).QNote = q_note;

        end
    end
end

% Collect the results in a single table
results = struct2table(runs);

% Overwrite the previous results after completing all experiments
resultsFile = fullfile(resultsFolder, ...
    'ncg_modnewton_results.txt');

writetable(results, resultsFile, 'Delimiter', '\t');

% Display the main quantities used in the report
disp(results(:, {'Problem', 'Method', 'n', 'GradNorm', ...
    'Iterations', 'Kmax', 'Converged', 'Q', 'Seconds'}))

fprintf('\nTotal runs: %d\n', height(results));
fprintf('Gradient tolerance satisfied: %d\n', ...
    sum(results.Converged));

fprintf('Results saved in %s\n', resultsFile);

end