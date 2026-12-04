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

gamma1 = gamma_diag(1, p);  % coefficient of the first sine term
gamman = gamma_diag(n, p);  % coefficient of the last sine term

diagH = i .* cos(x);  % second derivative of i*(1-cos(x_i))

diagH(1) = diagH(1) - gamma1 * sin(x(1));  % second derivative of +gamma_1*sin(x_1)
diagH(n) = diagH(n) + gamman * sin(x(n));  % second derivative of -gamma_n*sin(x_n)

hessf = spdiags(diagH, 0, n, n);  % build an n-by-n sparse matrix with diagH on its main diagonal
end
