function fx = f_diag(x, p)
% Diagonal-Hessian function from Appendix A.2
% x = current point; p = parameter assigned to our group (4)

% The sine terms do not cancel because each term is multiplied by its index
% Their resulting coefficients are 2*gamma_i for i = 1,...,n-1
% The last sine term has coefficient -(n-1)*gamma_n

x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2 % the assignment only considers n >= 2
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector [1; 2; ...; n] used as coefficients in the sum

gamma = gamma_diag(i, p);  % compute all coefficients gamma_i(p)

sine_coeff = 2 * gamma;  % coefficients of the sine terms
sine_coeff(n) = -(n - 1) * gamma(n);  % adjust the coefficient of the last sine term

fx = sum(2 * i .* sin(x / 2).^2) + sum(sine_coeff .* sin(x));
% use a numerically more stable expression for 1-cos(x_i) near zero
%fx = sum(i .* (1 - cos(x))) + sum(sine_coeff .* sin(x));
end
