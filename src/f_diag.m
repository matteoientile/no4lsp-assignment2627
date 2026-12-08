function fx = f_diag(x, p)
% Diagonal-Hessian function from Appendix A.2
% x = current point; p = parameter assigned to our group (4)

x = x(:);  % column vector for the component-wise products
n = numel(x);  % count the number of variables in x

if n < 2 
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector as coefficients in the sum
gamma = gamma_diag(i, p);  % compute all coefficients gamma_i(p)

% For i < n the two neighbouring weights give (i+1) - (i-1) = 2
sine_coeff = 2 * gamma;
sine_coeff(n) = -(n - 1) * gamma(n);  % only the negative term remains

% 2*sin(x_i/2)^2 avoids cancellation in 1-cos(x_i) close to zero
fx = sum(2 * i .* sin(x / 2).^2) + sum(sine_coeff .* sin(x));
end
