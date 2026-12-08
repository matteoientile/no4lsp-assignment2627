% Check the exact derivatives of Appendix A.2 at a five-dimensional point
testFolder = fileparts(mfilename('fullpath'));
addpath(fullfile(fileparts(testFolder), 'src'));

p = 4;
x = [0.6; -1.0; 0.2; 0.9; -0.4];
n = numel(x);
h = 1e-6;
f = @(z) f_diag(z, p);
gradf = @(z) gradf_diag(z, p);
g_exact = gradf(x);
H_exact = hessf_diag(x, p);

g_num = zeros(n, 1);
H_num = zeros(n, n);  % small dense reference, including the mixed derivatives
for j = 1:n
    step = zeros(n, 1);
    step(j) = h;
    % Vary only x_j to estimate gradient entry j and Hessian column j
    g_num(j) = (f(x + step) - f(x - step)) / (2*h);
    H_num(:, j) = (gradf(x + step) - gradf(x - step)) / (2*h);
end

grad_error = norm(g_exact - g_num);
hess_error = norm(H_exact - H_num, 'fro');  % error over all matrix entries
fprintf('\nGradient error: %.3e\nHessian error:  %.3e\n', grad_error, hess_error);
assert(grad_error < 1e-5, 'Gradient check failed');
assert(hess_error < 1e-5, 'Hessian check failed');
assert(issparse(H_exact) && isdiag(H_exact), 'Expected a sparse diagonal Hessian');
disp('Gradient and Hessian checks passed');
