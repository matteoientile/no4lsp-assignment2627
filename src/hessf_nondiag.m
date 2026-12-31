function [hessf] = hessf_nondiag(x)
% Exact sparse Hessian of Problem 79
% H = J' * J - diag(r)/5, where J is the tridiagonal residual Jacobian
% Two variables share a residual only if their indices differ by at most two

x = x(:); % convert x into a column vector
n = length(x);

xi   = x(2:end-1); % x_{i} (length n-2)
xim1 = x(1:end-2); % x_{i-1} (length n-2)
xip1 = x(3:end); % x_{i+1} (length n-2)

% Main diagonal H_ii for i = 1, ..., n
% The neighbouring residuals contribute 1 at the first entry,
% 1 + 4 in the interior and 4 at the last entry
hess_x1 = (3 - x(1)/5)^2 + 1 - (1/5)*(x(1)*(3 - x(1)/10) + 1 - 2*x(2));  % H11 entry
hess_xi = (3 - xi/5).^2 + 5 - (1/5)*((3 - xi/10).*xi + 1 - xim1 - 2*xip1);  % Hii for i=2,...,n-1 entry
hess_xn = (3 - x(end)/5)^2 + 4 - (1/5)*(x(end)*(3 - x(end)/10) + 1 - x(end-1));  % Hnn entry
maindiag = [hess_x1; hess_xi; hess_xn]; % main diag

% First subdiagonal and superdiagonal (identical by symmetry, length n-1)
off1 = -9 + (2*x(1:end-1) + x(2:end))/5;

% Second subdiagonal and superdiagonal (all 2s, column vector of length n)
off2 = 2 * ones(n, 1);

% Assemble the five diagonals using sparse storage
% Zero padding aligns the first off-diagonals for spdiags
B = [off2, [off1; 0], maindiag, [0; off1], off2];
hessf = spdiags(B, -2:2, n, n);

end