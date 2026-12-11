function [hessf] = hessf_nondiag_fd(x, h, gradf)
% SMART FINITE-DIFFERENCE SPARSE HESSIAN - PROBLEM 79 (non-diag)
% Implements both Case 1 (exact gradf) and Case 2 
% - Case 1 (gradf provided): exploit FW-FD formula, Hessian = Jacobian(Gradient)
% - Case 2 (gradf omitted): direct 2nd-order vectorized FD on r 

x = x(:);
n = length(x);

if nargin >= 3 && ~isempty(gradf) %i.e. if gradf is given as input parameter

    % CASE 1: Exact gradient KNOWN

    g0 = gradf(x); % gradient of f(x)
    B = zeros(n, 5); % columns correspond to non-null diagonals [-2, -1, 0, +1, +2]

    for m = 1:min(5, n) 
        cols = (m:5:n)'; % col index, from m to n with step length 5 
        v = zeros(n, 1); % e_i vector
        v(cols) = 1; % put 1 at entry 'i' of vector e_i
        delta = (gradf(x + h * v) - g0) / h; % Hf \approx FW-FD formula exploiting EXACT gradient 

        % Main diagonal (d = 0, entry (j,j) ) 
        B(cols, 3) = delta(cols);

        % First subdiagonal (d = -1, entry (j+1, j))
        c = cols(cols <= n - 1);
        B(c, 2) = delta(c + 1);

        % Second subdiagonal (d = -2, entry (j+2, j))
        c = cols(cols <= n - 2);
        B(c, 1) = delta(c + 2);

        % First superdiagonal (d = +1, entry (j-1, j))
        c = cols(cols >= 2);
        B(c, 4) = delta(c - 1);

        % Second superdiagonal (d = +2, entry (j-2, j))
        c = cols(cols >= 3);
        B(c, 5) = delta(c - 2);
    end

    H_raw = spdiags(B, -2:2, n, n); % create sparse (n x n) Hessian taking the 5 diagonals (-2:2) from B 
    % H_raw non symmetric due to floating-point and truncation: 
    % impose exact symmetry (Prof suggestion) 
    hessf = 0.5 * (H_raw + H_raw'); 


else
    % CASE 2: Unknown gradient -> directly exploit 2nd order formulations 
    x_boundaries = [0; x; 0]; % include x_0 = 0 and x_{n+1} = 0
    xhp = x + h;
    xhm = x - h;

    % r = 0.5 * r_k(x_{k-1}, x_k, x_{k+1})^2
    r = @(xm, xc, xp) 0.5 * ( (3 - xc./10).*xc + 1 - xm - 2*xp ).^2;

    % Main diagonal (i = 1, 2..n-1, n) --> 2nd order FD: (f(x+hei) - 2f(x) + f(x) - hei)/h^2
    d1 = ( r(0, xhp(1), x(2)) - 2*r(0, x(1), x(2)) + r(0, xhm(1), x(2)) ...
        + r(xhp(1), x(2), x_boundaries(4)) - 2*r(x(1), x(2), x_boundaries(4)) + r(xhm(1), x(2), x_boundaries(4)) ) / (h^2);

    di = ( r(x_boundaries(1:end-4), x(1:end-2), xhp(2:end-1)) - 2*r(x_boundaries(1:end-4), x(1:end-2), x(2:end-1)) + r(x_boundaries(1:end-4), x(1:end-2), xhm(2:end-1)) ...
        + r(x(1:end-2), xhp(2:end-1), x(3:end)) - 2*r(x(1:end-2), x(2:end-1), x(3:end)) + r(x(1:end-2), xhm(2:end-1), x(3:end)) ...
        + r(xhp(2:end-1), x(3:end), x_boundaries(5:end)) - 2*r(x(2:end-1), x(3:end), x_boundaries(5:end)) + r(xhm(2:end-1), x(3:end), x_boundaries(5:end)) ) / (h^2);

    dn = ( r(x_boundaries(end-3), x(end-1), xhp(end)) - 2*r(x_boundaries(end-3), x(end-1), x(end)) + r(x_boundaries(end-3), x(end-1), xhm(end)) ...
        + r(x(end-1), xhp(end), 0) - 2*r(x(end-1), x(end), 0) + r(x(end-1), xhm(end), 0) ) / (h^2);

    maindiag = [d1; di; dn];

    % Off the main diagonal terms --> 2nd order FD: ( f(x+hei + hej) - f(x+hei) - f(x+hej) + f(x))/h^2
    % First off-diagonal (i = 1, ..., n-1; length n-1)
    off1 = ( r(x_boundaries(1:end-3), xhp(1:end-1),xhp(2:end)) ...
        - r(x_boundaries(1:end-3),xhp(1:end-1),x(2:end)) ...
        - r(x_boundaries(1:end-3),x(1:end-1),xhp(2:end)) ...
        + r(x_boundaries(1:end-3),x(1:end-1),x(2:end)) ...
        + r(xhp(1:end-1), xhp(2:end), x_boundaries(4:end)) ...
        - r(xhp(1:end-1),x(2:end),x_boundaries(4:end)) ...
        - r(x(1:end-1),xhp(2:end),x_boundaries(4:end)) ...
        + r(x(1:end-1),x(2:end), x_boundaries(4:end)) ) / (h^2);

    % Second off-diagonal (i = 1, ..., n-2; length n-2)
    off2_vals = ( r(xhp(1:end-2), x(2:end-1), xhp(3:end)) ...
        - r(xhp(1:end-2), x(2:end-1), x(3:end)) ...
        - r(x(1:end-2), x(2:end-1), xhp(3:end)) ...
        + r(x(1:end-2), x(2:end-1), x(3:end)) ) /(h^2);

    % Assemble Hessian
    B = [[off2_vals; 0; 0], [off1; 0], maindiag, [0; off1], [0; 0; off2_vals]];
    hessf = spdiags(B, -2:2, n, n);
end

end