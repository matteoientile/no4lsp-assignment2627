function hessf = hessf_diag(x, p)
% Hessian of the diagonal-Hessian function
% Each gradient component depends only on its corresponding variable
% Therefore, all mixed second derivatives are zero

x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2  % the assignment only considers n >= 2
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector [1; 2; ...; n] used as coefficients

gamma = gamma_diag(i, p);  % compute all coefficients gamma_i(p)

sine_coeff = 2 * gamma;  % coefficients of the sine terms
sine_coeff(n) = -(n - 1) * gamma(n);  % adjust the coefficient of the last sine term

diagH = i .* cos(x) - sine_coeff .* sin(x);
% compute the second derivative of the objective function component-wise

hessf = spdiags(diagH, 0, n, n);  % build an n-by-n sparse matrix with diagH on its main diagonal
end
