
function plot_paths_n2()
% Optimization paths for the diagonal function (n = 2), Point 6
% Trajectories are computed directly by NCG and Modified Newton

sourceFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(sourceFolder);
resultsFolder = fullfile(projectFolder, 'test_results');
figuresFolder = fullfile(projectFolder, 'figures');
addpath(sourceFolder);

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end
if ~isfolder(figuresFolder)
    mkdir(figuresFolder);
end

required = {'f_diag', 'gradf_diag', 'hessf_diag', 'gamma_diag', ...
    'gradf_diag_fd', 'hessf_diag_fd', ...
    'ncg_backtrack', 'modnewton_backtrack', 'rate_of_convergence'};
for j = 1:length(required)
    assert(exist(required{j}, 'file') > 0, 'Missing function: %s', required{j})
end

% Same parameters used for n = 2 in Points 3, 4 and 5
p = 4;
n = 2;
seed = 357948;
xbar = ones(n, 1);
f = @(x) f_diag(x, p);
grad_exact = @(x) gradf_diag(x, p);
hess_exact = @(x) hessf_diag(x, p);
hGrad = 1e-4;
hHess = 1e-4;
grad_fd = @(x) gradf_diag_fd(x, p, hGrad);
hess_fd = @(x) hessf_diag_fd(x, p, hHess);

settings = struct('kmax_ncg', 500, 'tolgrad_ncg', 1e-6, ...
    'kmax_newton', 100, 'tolgrad_newton', 1e-6, ...
    'c1', 1e-4, 'rho', 0.5, 'alpha0', 1, ...
    'btmax', 50, 'bkmax', 50, 'beta', 1);

% Save numerical results in a text file
resultsFile = fullfile(resultsFolder, 'plot_paths_n2_results.txt');
if isfile(resultsFile)
    delete(resultsFile);
end
diary(resultsFile);
diary on
cleanup = onCleanup(@() diary('off'));

% Compute the reference minimizer used in the random starting-point test
[xhat, ~, ~, ~, ~, ~, ~, ~, ref_flag] = ...
    modnewton_backtrack(xbar, f, grad_exact, hess_exact, ...
    settings.kmax_newton, settings.tolgrad_newton, ...
    settings.c1, settings.rho, settings.btmax, settings.bkmax, settings.beta);
if string(ref_flag) ~= "Gradient tolerance satisfied"
    error('Reference minimizer unavailable for n = 2')
end

% Use the same periodic representative as in the updated Point 5 test
% The objective is 2*pi-periodic in each coordinate
xhat = xbar + mod(xhat - xbar + pi, 2*pi) - pi;
assert(norm(grad_exact(xhat)) <= settings.tolgrad_newton, ...
    'Periodic reference does not satisfy the gradient tolerance')

% Reproduce the perturbed starting point used for n = 2 in Point 5
% The assignment gives a covariance, so randn uses its square root
rng(seed, 'twister');
sigma = sqrt(norm(xbar - xhat) / 3);
xtilde = xbar + sigma * randn(n, 1);

fprintf('OPTIMIZATION PATHS - DIAGONAL FUNCTION (p = 4, n = 2)\n');
fprintf('Random seed: %d | hGrad = %.0e | hHess = %.0e\n', seed, hGrad, hHess);
fprintf('Reference point: [%.10f; %.10f]\n', xhat(1), xhat(2));
fprintf('Suggested start: [%.10f; %.10f]\n', xbar(1), xbar(2));
fprintf('Perturbed start: [%.10f; %.10f]\n', xtilde(1), xtilde(2));
fprintf('Noise standard deviation: %.6e\n', sigma);

labels = {'Modified Newton - exact', 'NCG-FR - exact', ...
    'Modified Newton - exact grad / FD Hess', ...
    'Modified Newton - FD grad / FD Hess', 'NCG-FR - FD grad'};
paths = cell(2, 5);

% The methods return accepted iterates in xseq, excluding x0
% Run all five derivative configurations from both starting points
for side = 1:2
    if side == 1
        x0 = xbar;
    else
        x0 = xtilde;
    end

    fprintf('\n============================================================\n');
    fprintf('Starting point %d: [%.10f; %.10f]\n', side, x0(1), x0(2));
    fprintf('============================================================\n');

    for caseId = 1:5
        [xk, fk, gradnorm, k, xseq, flag] = run_path(caseId, x0, f, ...
            grad_exact, hess_exact, grad_fd, hess_fd, settings);

        % Add x0 to obtain the complete trajectory from the solver output
        assert(isequal(size(xseq), [n, k]), ...
            'Incorrect trajectory size for case %d', caseId)
        path = [x0, xseq];
        paths{side, caseId} = path;

        fprintf('\nMethod: %s\n', labels{caseId});
        fprintf('Iterations: %d\n', k);
        fprintf('Final f(x): %.12g\n', fk);
        fprintf('Solver gradient norm: %.5e\n', gradnorm);
        fprintf('Exact gradient norm: %.5e\n', norm(grad_exact(xk)));
        fprintf('Status: %s\n', flag);
        fprintf('Trajectory (including initial point):\n');
        fprintf('  step              x1              x2\n');

        for j = 1:size(path, 2)
            fprintf('%6d %15.9f %15.9f\n', ...
                j-1, path(1, j), path(2, j));
        end
    end
end

% Set common axis limits using all the accepted points
allPoints = cat(2, paths{:});
xPad = max(0.25, 0.12 * (max(allPoints(1, :)) - min(allPoints(1, :))));
yPad = max(0.25, 0.12 * (max(allPoints(2, :)) - min(allPoints(2, :))));
xLimits = [min(allPoints(1, :)) - xPad, max(allPoints(1, :)) + xPad];
yLimits = [min(allPoints(2, :)) - yPad, max(allPoints(2, :)) + yPad];

% Evaluate f on a grid for the contour background
[x1, x2] = meshgrid(linspace(xLimits(1), xLimits(2), 180), ...
    linspace(yLimits(1), yLimits(2), 180));
fGrid = arrayfun(@(u, v) f([u; v]), x1, x2);

lineStyles = {'-', '-', '--', ':', '--'};
colors = lines(5);
fig = figure('Color', 'w', 'Position', [100, 100, 1300, 570]);

for side = 1:2
    ax = subplot(1, 2, side);
    contour(ax, x1, x2, fGrid, 22, 'LineColor', [0.78 0.78 0.78]);
    hold(ax, 'on');
    handles = gobjects(1, 5);

    for caseId = 1:5
        path = paths{side, caseId};
        handles(caseId) = plot(ax, path(1, :), path(2, :), ...
            'Color', colors(caseId, :), 'LineStyle', lineStyles{caseId}, ...
            'LineWidth', 1.5);
        plot(ax, path(1, end), path(2, end), 'o', ...
            'Color', colors(caseId, :), 'MarkerFaceColor', colors(caseId, :), ...
            'MarkerSize', 4, 'HandleVisibility', 'off');
    end

    if side == 1
        x0 = xbar;
        title(ax, 'Suggested starting point');
        firstAxis = ax;
        legendHandles = handles;
    else
        x0 = xtilde;
        title(ax, 'Perturbed starting point');
    end

    plot(ax, x0(1), x0(2), 'kd', 'MarkerFaceColor', 'k', ...
        'MarkerSize', 7, 'HandleVisibility', 'off');
    xlabel(ax, 'x_1');
    ylabel(ax, 'x_2');
    xlim(ax, xLimits);
    ylim(ax, yLimits);
    axis(ax, 'equal');
    grid(ax, 'on');
    set(ax, 'FontSize', 10);
end

sgtitle('Problem 16 (p = 4) - optimization paths, n = 2');
legend(firstAxis, legendHandles, labels, 'Location', 'southoutside', ...
    'Orientation', 'horizontal', 'NumColumns', 2, 'FontSize', 8);

pdfFile = fullfile(figuresFolder, 'paths_problem16_n2.pdf');
pngFile = fullfile(figuresFolder, 'paths_problem16_n2.png');

exportgraphics(fig, pdfFile, 'ContentType', 'vector');
exportgraphics(fig, pngFile, 'Resolution', 250);

fprintf('\nFigure saved in %s\n', pdfFile);
fprintf('Figure saved in %s\n', pngFile);

diary off
fprintf('Trajectory log saved in %s\n', resultsFile);
end

function [xk, fk, gradnorm, k, xseq, flag] = run_path(caseId, x0, f, ...
    grad_exact, hess_exact, grad_fd, hess_fd, settings)
% Use the same derivative combinations as the random starting-point tests

switch caseId
    case 1
        gradf = grad_exact;
        Hessf = hess_exact;
    case 2
        gradf = grad_exact;
    case 3
        gradf = grad_exact;
        Hessf = hess_fd;
    case 4
        gradf = grad_fd;
        Hessf = hess_fd;
    case 5
        gradf = grad_fd;
    otherwise
        error('Invalid derivative configuration')
end

% NCG uses only the gradient; Modified Newton also uses the Hessian
if caseId == 2 || caseId == 5
    [xk, fk, gradnorm, k, xseq, ~, ~, ~, flag] = ...
        ncg_backtrack(x0, f, gradf, settings.kmax_ncg, ...
        settings.tolgrad_ncg, settings.c1, settings.rho, ...
        settings.btmax, "FR", settings.alpha0);
else
    [xk, fk, gradnorm, k, xseq, ~, ~, ~, flag] = ...
        modnewton_backtrack(x0, f, gradf, Hessf, ...
        settings.kmax_newton, settings.tolgrad_newton, ...
        settings.c1, settings.rho, settings.btmax, ...
        settings.bkmax, settings.beta);
end
end
