function gradf = gradf_diag(x, p)
% Gradient of the diagonal-Hessian function
% Each component contains the first derivative with respect to x_i
% Only the first and last components include additional sine terms

x = x(:);  % convert x into a column vector
n = numel(x);  % count the number of variables in x

if n < 2  % the assignment only considers n >= 2
    error('The assignment uses dimensions n >= 2');
end

i = (1:n)';  % column vector [1; 2; ...; n] used as coefficients

gamma1 = gamma_diag(1, p);  % coefficient of the first sine term
gamman = gamma_diag(n, p);  % coefficient of the last sine term

gradf = i .* sin(x);  % derivative of i*(1-cos(x_i)) for every component

gradf(1) = gradf(1) + gamma1 * cos(x(1));  % add derivative of +gamma_1*sin(x_1)
gradf(n) = gradf(n) - gamman * cos(x(n));  % add derivative of -gamma_n*sin(x_n)
end
