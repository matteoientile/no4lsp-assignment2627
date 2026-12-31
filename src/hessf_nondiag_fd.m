function [hessf] = hessf_nondiag_fd(x, h, gradf)
% Sparse Hessian approximation for Problem 79
% Supply gradf for grouped gradient differences or omit it for direct differences

if ~isscalar(h) || ~isfinite(h) || h <= 0
    error('Choose a positive, finite step h')
end

x = x(:);
n = length(x);

if nargin >= 3 && ~isempty(gradf)

    % Columns five indices apart have disjoint row supports
    g0 = gradf(x);
    B = zeros(n, 5);

    for m = 1:min(5, n)
        cols = (m:5:n)';
        % Perturb the entire group in one gradient evaluation
        v = zeros(n, 1);
        v(cols) = 1;
        delta = (gradf(x + h * v) - g0) / h;

        % Store the entries by column for spdiags in the order -2 to 2
        B(cols, 3) = delta(cols);

        c = cols(cols <= n - 1);
        B(c, 2) = delta(c + 1);

        c = cols(cols <= n - 2);
        B(c, 1) = delta(c + 2);

        c = cols(cols >= 2);
        B(c, 4) = delta(c - 1);

        c = cols(cols >= 3);
        B(c, 5) = delta(c - 2);
    end

    % Average the two triangles to enforce symmetry before Cholesky
    H_raw = spdiags(B, -2:2, n, n);
    hessf = 0.5 * (H_raw + H_raw');

else
    % Pad the variables with the prescribed zero boundary values
    x_boundaries = [0; x; 0];
    xhp = x + h;
    xhm = x - h;

    % Each psi is half the square of a single residual
    psi = @(xm, xc, xp) 0.5 * ( (3 - xc./10).*xc + 1 - xm - 2*xp ).^2;

    % Use centered second differences for the main diagonal
    d1 = ( psi(0, xhp(1), x(2)) - 2*psi(0, x(1), x(2)) + psi(0, xhm(1), x(2)) ...
        + psi(xhp(1), x(2), x_boundaries(4)) ...
        - 2*psi(x(1), x(2), x_boundaries(4)) ...
        + psi(xhm(1), x(2), x_boundaries(4)) ) / (h^2);

    % Each interior diagonal entry uses three contributions
    di = ( psi(x_boundaries(1:end-4), x(1:end-2), xhp(2:end-1)) ...
        - 2*psi(x_boundaries(1:end-4), x(1:end-2), x(2:end-1)) ...
        + psi(x_boundaries(1:end-4), x(1:end-2), xhm(2:end-1)) ...
        + psi(x(1:end-2), xhp(2:end-1), x(3:end)) ...
        - 2*psi(x(1:end-2), x(2:end-1), x(3:end)) ...
        + psi(x(1:end-2), xhm(2:end-1), x(3:end)) ...
        + psi(xhp(2:end-1), x(3:end), x_boundaries(5:end)) ...
        - 2*psi(x(2:end-1), x(3:end), x_boundaries(5:end)) ...
        + psi(xhm(2:end-1), x(3:end), x_boundaries(5:end)) ) / (h^2);

    % Only the last two contributions involve x_n
    dn = ( psi(x_boundaries(end-3), x(end-1), xhp(end)) ...
        - 2*psi(x_boundaries(end-3), x(end-1), x(end)) ...
        + psi(x_boundaries(end-3), x(end-1), xhm(end)) ...
        + psi(x(end-1), xhp(end), 0) ...
        - 2*psi(x(end-1), x(end), 0) ...
        + psi(x(end-1), xhm(end), 0) ) / (h^2);

    maindiag = [d1; di; dn];

    % A neighbouring pair shares two terms in the forward mixed difference
    off1 = ( psi(x_boundaries(1:end-3), xhp(1:end-1),xhp(2:end)) ...
        - psi(x_boundaries(1:end-3),xhp(1:end-1),x(2:end)) ...
        - psi(x_boundaries(1:end-3),x(1:end-1),xhp(2:end)) ...
        + psi(x_boundaries(1:end-3),x(1:end-1),x(2:end)) ...
        + psi(xhp(1:end-1), xhp(2:end), x_boundaries(4:end)) ...
        - psi(xhp(1:end-1),x(2:end),x_boundaries(4:end)) ...
        - psi(x(1:end-1),xhp(2:end),x_boundaries(4:end)) ...
        + psi(x(1:end-1),x(2:end), x_boundaries(4:end)) ) / (h^2);

    % A pair at distance two shares only the middle term
    off2_vals = ( psi(xhp(1:end-2), x(2:end-1), xhp(3:end)) ...
        - psi(xhp(1:end-2), x(2:end-1), x(3:end)) ...
        - psi(x(1:end-2), x(2:end-1), xhp(3:end)) ...
        + psi(x(1:end-2), x(2:end-1), x(3:end)) ) /(h^2);

    % Pad each diagonal according to its offset in spdiags
    B = [[off2_vals; 0; 0], [off1; 0], maindiag, [0; off1], [0; 0; off2_vals]];
    hessf = spdiags(B, -2:2, n, n);
end

end
