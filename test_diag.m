% Check the diagonal function and its exact derivatives
% Numerical differences are used only to validate our formulas

clear; clc;
addpath('src');  % make the functions inside src accessible

p = 4;  % example group parameter, to be confirmed
x = [0.6; -1.0; 0.2; 0.9; -0.4];  % test point with five variables
n = numel(x);
h = 1e-6;  % small perturbation used for numerical checks

f = @(z) f_diag(z, p);  % function handle for f(x)
gradf = @(z) gradf_diag(z, p);  % function handle for the gradient
Hessf = @(z) hessf_diag(z, p);  % function handle for the Hessian

g_exact = gradf(x);  % gradient computed with our analytical formula
H_exact = Hessf(x);  % Hessian computed with our analytical formula

g_num = zeros(n, 1);  % store numerical gradient components
H_num = zeros(n, n);  % store numerical Hessian columns

for j = 1:n
    e = zeros(n, 1);  % initialize a vector of zeros
    e(j) = 1;  % select the variable x_j to perturb

    g_num(j) = (f(x + h*e) - f(x - h*e)) / (2*h);  % numerical first derivative

    H_num(:, j) = (gradf(x + h*e) - gradf(x - h*e)) / (2*h);  % numerical Hessian column
end

grad_error = norm(g_exact - g_num);  % compare exact and numerical gradients
hess_error = norm(full(H_exact) - H_num, 'fro');  % compare exact and numerical Hessians

fprintf('Gradient error: %.3e\n', grad_error);
fprintf('Hessian error:  %.3e\n', hess_error);

assert(grad_error < 1e-5, 'Gradient check failed');
assert(hess_error < 1e-5, 'Hessian check failed');
assert(issparse(H_exact), 'The Hessian must be sparse');

disp('Gradient and Hessian checks passed');
