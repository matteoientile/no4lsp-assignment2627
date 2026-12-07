% Check the diagonal function and its exact derivatives
% Numerical differences are used only to validate our formulas

clear; clc;

addpath('../src');  % access the functions inside src

%% Test parameters

p = 4;
x = [0.6; -1.0; 0.2; 0.9; -0.4];
n = numel(x);

h = 1e-6;  % small perturbation used for numerical checks

% Define the function handles
f = @(z) f_diag(z, p);
gradf = @(z) gradf_diag(z, p);
Hessf = @(z) hessf_diag(z, p);

%% Exact derivatives

g_exact = gradf(x);
H_exact = Hessf(x);

%% Numerical derivatives

g_num = zeros(n, 1);
H_num = zeros(n, n);

for j = 1:n

    e = zeros(n, 1);
    e(j) = 1;

    % Numerical first derivative
    g_num(j) = (f(x + h*e) - f(x - h*e)) / (2*h);

    % Numerical Hessian column
    H_num(:, j) = (gradf(x + h*e) - gradf(x - h*e)) / (2*h);

end

%% Compare exact and numerical derivatives

grad_error = norm(g_exact - g_num);
hess_error = norm(full(H_exact) - H_num, 'fro');

fprintf('\nGradient error: %.3e\n', grad_error);
fprintf('Hessian error:  %.3e\n', hess_error);

%% Check the results

assert(grad_error < 1e-5, 'Gradient check failed');
assert(hess_error < 1e-5, 'Hessian check failed');
assert(issparse(H_exact), 'The Hessian must be sparse');

disp('Gradient and Hessian checks passed');
