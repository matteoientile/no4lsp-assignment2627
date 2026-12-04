function gamma = gamma_diag(i, p)
% Compute the coefficients gamma_i(p) 
% i = index of the coefficient; p = parameter assigned to our group (4)

if ~isscalar(p) || p ~= floor(p) || p < 0 || p > 9
    error('The parameter p must be an integer between 0 and 9');
end

gamma = 1 + (0.5 * p) ./ (9 + i.^2) .* (1 + 0.2 * (-1).^(p + i));
% element-wise operations (i can be a single index or a vector)
end
