function gradfx = gradf_diag_fd(x, p, h)
% Central finite differences for the diagonal function gradient
% Each component is computed from its scalar contribution to f

if ~isscalar(h) || ~isfinite(h) || h <= 0
    error('Choose a positive, finite step h')
end

x = x(:);
n = length(x);
i = (1:n)';
gamma = gamma_diag(i, p);

% Coefficients of the separable sine terms
a = 2 * gamma;
a(n) = -(n - 1) * gamma(n);

% Evaluate each scalar term at x_i + h and x_i - h
fp = 2 * i .* sin((x + h) / 2).^2 + a .* sin(x + h);
fm = 2 * i .* sin((x - h) / 2).^2 + a .* sin(x - h);

gradfx = (fp - fm) / (2 * h);
end
