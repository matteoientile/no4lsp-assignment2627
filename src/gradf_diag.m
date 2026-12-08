function gradf = gradf_diag(x, p)
% Exact Gradient of the diagonal-Hessian function
x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2  
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';
gamma = gamma_diag(i, p);
sine_coeff = 2 * gamma;
sine_coeff(n) = -(n - 1) * gamma(n);  % boundary coefficient in f

% Entry i is the derivative of i*(1-cos(x_i)) + sine_coeff(i)*sin(x_i)
gradf = i .* sin(x) + sine_coeff .* cos(x); % component-wise derivative

end
