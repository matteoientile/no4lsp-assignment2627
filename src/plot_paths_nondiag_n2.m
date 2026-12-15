function plot_paths_nondiag_n2()
% Optimization paths for Problem 79 (q = 8, sparse non-diagonal Hessian, n = 2), Point 6
% Trajectories are computed directly by NCG-PR and Modified Newton

scriptFolder = fileparts(mfilename('fullpath'));
projectFolder = fileparts(scriptFolder);
sourceFolder = fullfile(projectFolder, 'src');
resultsFolder = fullfile(projectFolder, 'test_results');
figuresFolder = fullfile(projectFolder, 'figures');
addpath(sourceFolder);

if ~isfolder(resultsFolder)
    mkdir(resultsFolder);
end
if ~isfolder(figuresFolder)
    mkdir(figuresFolder);
end

required = {'f_nondiag', 'gradf_nondiag', 'hessf_nondiag', ...
    'gradf_nondiag_fd', 'hessf_nondiag_fd', ...
    'ncg_backtrack', 'modnewton_backtrack', 'rate_of_convergence'};
for j = 1:length(required)
    assert(exist(required{j}, 'file') > 0, 'Missing function: %s', required{j})
end

% Same parameters used for n = 2 in Points 3, 4 and 5
n = 2;
seed = 357948;
xbar = -ones(n, 1);
f = @(x) f_nondiag(x);
grad_exact = @(x) gradf_nondiag(x);
hess_exact = @(x) hessf_nondiag(x);

% Winning step sizes selected in Point 4 (Table 3) for n = 2
hHess_case3 = 1e-8;
hGrad_case4 = 1e-12;
hHess_case4 = 1e-4;
hGrad_case5 = 1e-8;

fd_handles = struct( ...
    'hess_case3', @(x) hessf_nondiag_fd(x, hHess_case3, grad_exact), ...
    'grad_case4', @(x) gradf_nondiag_fd(x, hGrad_case4), ...
    'hess_case4', @(x) hessf_nondiag_fd(x, hHess_case4), ...
    'grad_case5', @(x) gradf_nondiag_fd(x, hGrad_case5));

settings = struct('kmax_ncg', 500, 'tolgrad_ncg', 1e-6, ...
    'kmax_newton', 100, 'tolgrad_newton', 1e-6, ...
    'c1', 1e-4, 'rho', 0.5, 'alpha0', 1, ...
    'btmax', 35, 'bkmax', 50, 'beta', 1e-3);

% Save numerical results in a text file
resultsFile = fullfile(resultsFolder, 'plot_paths_nondiag_n2_results.txt');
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
assert(norm(grad_exact(xhat)) <= settings.tolgrad_newton, ...
    'Reference point does not satisfy the gradient tolerance')

% Reproduce the perturbed starting point used for n = 2 in Point 5
rng(seed, 'twister');
sigma = sqrt(norm(xbar - xhat) / 3);
xtilde = xbar + sigma * randn(n, 1);

fprintf('OPTIMIZATION PATHS - PROBLEM 79 (q = 8, n = 2)\n');
fprintf('Random seed: %d | hHess(c3)=%.0e | hGrad(c4)=%.0e, hHess(c4)=%.0e | hGrad(c5)=%.0e\n', ...
    seed, hHess_case3, hGrad_case4, hHess_case4, hGrad_case5);
fprintf('Reference point: [%.10f; %.10f]\n', xhat(1), xhat(2));
fprintf('Suggested start: [%.10f; %.10f]\n', xbar(1), xbar(2));
fprintf('Perturbed start: [%.10f; %.10f]\n', xtilde(1), xtilde(2));
fprintf('Noise standard deviation: %.6e\n', sigma);

labels = {'Modified Newton - exact', 'NCG-PR - exact', ...
    'Modified Newton - exact grad / FD Hess', ...
    'Modified Newton - FD grad / FD Hess', 'NCG-PR - FD grad'};
paths = cell(2, 5);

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
            grad_exact, hess_exact, fd_handles, settings);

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

% Set common axis limits using all accepted points
allPoints = cat(2, paths{:});
xPad = max(0.25, 0.12 * (max(allPoints(1, :)) - min(allPoints(1, :))));
yPad = max(0.25, 0.12 * (max(allPoints(2, :)) - min(allPoints(2, :))));
xLimits = [min(allPoints(1, :)) - xPad, max(allPoints(1, :)) + xPad];
yLimits = [min(allPoints(2, :)) - yPad, max(allPoints(2, :)) + yPad];

% Evaluate f on a grid for the contour background
[x1, x2] = meshgrid(linspace(xLimits(1), xLimits(2), 220), ...
    linspace(yLimits(1), yLimits(2), 220));
fGrid = arrayfun(@(u, v) f([u; v]), x1, x2);

% Concentrate contour levels near the minimizer while covering outer slopes
fMax = max(fGrid(:));
levels = unique([0.005, 0.02, 0.05, 0.12, 0.25, 0.45, 0.75, ...
    linspace(1.2, fMax, 16)]);

lineStyles = {'-', '-', '--', ':', '--'};
colors = lines(5);

% Force light theme so MATLAB Dark Mode never inverts figure/axes/legend colors
fig = figure('Color', 'w', 'Position', [100, 100, 1200, 560]);
try
    fig.Theme = 'light';
catch
end

tl = tiledlayout(fig, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
sg = title(tl, 'Problem 79 (q = 8) - optimization paths, n = 2', ...
    'Color', 'k', 'FontWeight', 'bold', 'FontSize', 13); %#ok<NASGU>

for side = 1:2
    ax = nexttile(tl, side);
    set(ax, 'Color', 'w', 'XColor', 'k', 'YColor', 'k', ...
        'GridColor', [0.82 0.82 0.82], 'GridAlpha', 0.6, 'Box', 'on');
    contour(ax, x1, x2, fGrid, levels, 'LineColor', [0.76 0.76 0.76]);
    hold(ax, 'on');
    handles = gobjects(1, 5);

    for caseId = 1:5
        path = paths{side, caseId};
        handles(caseId) = plot(ax, path(1, :), path(2, :), ...
            'Color', colors(caseId, :), 'LineStyle', lineStyles{caseId}, ...
            'LineWidth', 1.6);
        plot(ax, path(1, end), path(2, end), 'o', ...
            'Color', colors(caseId, :), 'MarkerFaceColor', colors(caseId, :), ...
            'MarkerSize', 4.5, 'HandleVisibility', 'off');
    end

    if side == 1
        x0 = xbar;
        title(ax, 'Suggested starting point', 'Color', 'k');
        legendHandles = handles;
    else
        x0 = xtilde;
        title(ax, 'Perturbed starting point', 'Color', 'k');
    end

    plot(ax, x0(1), x0(2), 'kd', 'MarkerFaceColor', 'k', ...
        'MarkerSize', 7, 'HandleVisibility', 'off');
    xlabel(ax, 'x_1', 'Color', 'k');
    ylabel(ax, 'x_2', 'Color', 'k');
    xlim(ax, xLimits);
    ylim(ax, yLimits);
    axis(ax, 'equal');
    xlim(ax, xLimits);
    ylim(ax, yLimits);
    grid(ax, 'on');
    set(ax, 'FontSize', 10);
end

lgd = legend(legendHandles, labels, 'Orientation', 'horizontal', ...
    'NumColumns', 3, 'FontSize', 8.5, 'Color', 'w', ...
    'TextColor', 'k', 'EdgeColor', [0.2 0.2 0.2]);
lgd.Layout.Tile = 'south';

pdfFile = fullfile(figuresFolder, 'paths_problem79_n2.pdf');
pngFile = fullfile(figuresFolder, 'paths_problem79_n2.png');

exportgraphics(fig, pdfFile, 'ContentType', 'vector');
exportgraphics(fig, pngFile, 'Resolution', 250);

fprintf('\nFigure saved in %s\n', pdfFile);
fprintf('Figure saved in %s\n', pngFile);

diary off
fprintf('Trajectory log saved in %s\n', resultsFile);
end

function [xk, fk, gradnorm, k, xseq, flag] = run_path(caseId, x0, f, ...
    grad_exact, hess_exact, fd_handles, settings)

switch caseId
    case 1
        gradf = grad_exact;
        Hessf = hess_exact;
    case 2
        gradf = grad_exact;
    case 3
        gradf = grad_exact;
        Hessf = fd_handles.hess_case3;
    case 4
        gradf = fd_handles.grad_case4;
        Hessf = fd_handles.hess_case4;
    case 5
        gradf = fd_handles.grad_case5;
    otherwise
        error('Invalid derivative configuration')
end

if caseId == 2 || caseId == 5
    [xk, fk, gradnorm, k, xseq, ~, ~, ~, flag] = ...
        ncg_backtrack(x0, f, gradf, settings.kmax_ncg, ...
        settings.tolgrad_ncg, settings.c1, settings.rho, ...
        settings.btmax, "PR", settings.alpha0);
else
    [xk, fk, gradnorm, k, xseq, ~, ~, ~, flag] = ...
        modnewton_backtrack(x0, f, gradf, Hessf, ...
        settings.kmax_newton, settings.tolgrad_newton, ...
        settings.c1, settings.rho, settings.btmax, ...
        settings.bkmax, settings.beta);
end
end