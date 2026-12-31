function [gradf] = gradf_nondiag_fd(x, h)
% Forward differences of the local contributions to Problem 79
% Only terms with indices i-1, i and i+1 can depend on x_i

if ~isscalar(h) || ~isfinite(h) || h <= 0
    error('Choose a positive, finite step h')
end

x = x(:);
% Pad the variables with the prescribed zero boundary values
x_boundaries = [0; x; 0];
xh = x + h;

% Each psi is half the square of a single residual
psi = @(xm, xc, xp) 0.5 * ( (3 - xc./10).*xc + 1 - xm - 2*xp ).^2;

% The first component depends on the first two contributions
grad1 = ( psi(0, xh(1), x(2)) + psi(xh(1), x(2), x_boundaries(4)) ...
    - psi(0, x(1),  x(2)) - psi(x(1),  x(2), x_boundaries(4)) )/h;

% Perturb each interior variable in its three local contributions
gradi = ( psi(x_boundaries(1:end-4), x(1:end-2), xh(2:end-1)) ...
    + psi(x(1:end-2), xh(2:end-1), x(3:end)) ...
    + psi(xh(2:end-1), x(3:end), x_boundaries(5:end)) ...
    - psi(x_boundaries(1:end-4), x(1:end-2),  x(2:end-1)) ...
    - psi(x(1:end-2), x(2:end-1),x(3:end)) ...
    - psi(x(2:end-1), x(3:end), x_boundaries(5:end)) )/h;

% The last component depends on the last two contributions
gradn = ( psi(x_boundaries(end-3), x(end-1), xh(end)) + psi(x(end-1), xh(end), 0) ...
    - psi(x_boundaries(end-3), x(end-1), x(end))  - psi(x(end-1), x(end),  0) ) / h;

gradf = [grad1; gradi; gradn];

end
