function gamma = gamma_diag(i, p)
% Compute the coefficients gamma_i(p) defined in Appendix A.2
% i is the index of the coefficient and p is the assigned group parameter

if ~isscalar(p) || p ~= floor(p) || p < 0 || p > 9
    error('The parameter p must be an integer between 0 and 9');
end

gamma = 1 + (0.5 * p) ./ (9 + i.^2) .* (1 + 0.2 * (-1).^(p + i));
% Use element-wise operations so i can be a single index or a vector
end
