function Hessfx = hessf_diag_fd(x, p, h)
% Central finite differences for the diagonal function Hessian
% Only the diagonal is approximated, using the separable structure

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

% Second differences of the scalar terms
fp = 2 * i .* sin((x + h) / 2).^2 + a .* sin(x + h);
f0 = 2 * i .* sin(x / 2).^2 + a .* sin(x);
fm = 2 * i .* sin((x - h) / 2).^2 + a .* sin(x - h);

diagH = (fp - 2 * f0 + fm) / (h^2);
Hessfx = spdiags(diagH, 0, n, n);
end
