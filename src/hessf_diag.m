function hessf = hessf_diag(x, p)
% Exact sparse Hessian of the diagonal-Hessian function
x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2  
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)'; 
gamma = gamma_diag(i, p); 
sine_coeff = 2 * gamma;  % coefficients of the sine terms
sine_coeff(n) = -(n - 1) * gamma(n);  % adjust the coefficient of the last sine term

% Each gradient entry depends only on x_i, so all mixed second derivatives are zero
diagH = i .* cos(x) - sine_coeff .* sin(x); % component-wise for second derivative

hessf = spdiags(diagH, 0, n, n);  % sparse matrix that stores only the main diagonal
end
