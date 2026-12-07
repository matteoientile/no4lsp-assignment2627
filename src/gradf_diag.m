function gradf = gradf_diag(x, p)
% Gradient of the diagonal-Hessian function
% Each component contains the first derivative with respect to x_i
% The sine terms contribute additional cosine terms to every component

x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2  % the assignment only considers n >= 2
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector [1; 2; ...; n] used as coefficients

gamma = gamma_diag(i, p);  % compute all coefficients gamma_i(p)

sine_coeff = 2 * gamma;  % coefficients of the sine terms
sine_coeff(n) = -(n - 1) * gamma(n);  % adjust the coefficient of the last sine term

gradf = i .* sin(x) + sine_coeff .* cos(x);
% compute the derivative of the objective function component-wise
end
