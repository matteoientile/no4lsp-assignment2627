function [gradf] = gradf_nondiag_fd(x, h)
% SMART (Vectorized) FORWARD-FD GRADIENT - PROBLEM 79 (non-diag Hessian) 

% INPUT ARGS:
%   - x : column vector in R^n where to evaluate the derivative
%   - h : step size for FD

% OUTPUT ARG:
%   - gradf : approximated gradient with FW-FD

x = x(:);
x_boundaries = [0; x; 0]; % include x_0 = 0 and x_{n+1} = 0
xh = x + h;

% r(x_{j-1}, x_j, x_{j+1})
r = @(xm, xc, xp) 0.5 * ( (3 - xc./10).*xc + 1 - xm - 2*xp ).^2;

% We do not put 1/2 in the gradients, since we included into 'r' formula definition. 

% Boundary i = 1 (x_1 appears only in j = 1 and j = 2)
grad1 = ( r(0, xh(1), x(2)) + r(xh(1), x(2), x_boundaries(4)) ... %x_boundaries(4) = x_{3}
    - r(0, x(1),  x(2)) - r(x(1),  x(2), x_boundaries(4)) )/h;

% Interior i = 2, ..., n-1 (x_i appears in j = i-1, i, i+1)
gradi = ( r(x_boundaries(1:end-4), x(1:end-2), xh(2:end-1)) ... % x_boundaries(1:end-4) --> from x_0=0 to x_{n-3}
    + r(x(1:end-2), xh(2:end-1), x(3:end)) ... 
    + r(xh(2:end-1), x(3:end), x_boundaries(5:end)) ... x_boundaries(5:end) --> from x_4 to x_{n+1}(=0)
    - r(x_boundaries(1:end-4), x(1:end-2),  x(2:end-1)) ... 
    - r(x(1:end-2), x(2:end-1),x(3:end)) ...
    - r(x(2:end-1), x(3:end), x_boundaries(5:end)) )/h;

% Boundary i = n (x_n appears only in j = n-1 and j = n)
gradn = ( r(x_boundaries(end-3), x(end-1), xh(end)) + r(x(end-1), xh(end), 0) ...
    - r(x_boundaries(end-3), x(end-1), x(end))  - r(x(end-1), x(end),  0) ) / h;

gradf = [grad1; gradi; gradn];

end