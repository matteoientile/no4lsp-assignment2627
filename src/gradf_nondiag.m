function [gradf] = gradf_nondiag(x)
% Exact gradient of Problem 79
% Each variable x_i appears in at most three residuals
% g_i = (3 - x_i/5)*r_i - 2*r_(i-1) - r_(i+1)
% Missing residuals at either boundary contribute zero

x = x(:);  % convert x into a column vector
x_boundaries = [0; x; 0];  % include x_0 = 0 and x_(n+1) = 0

xi = x(2:end-1);
xip1 = x(3:end);
xim1 = x(1:end-2);
xip2 = x_boundaries(5:end);
xim2 = x_boundaries(1:end-4);

% Compute the first, last and interior components separately
% Interior components depend on x_i and its four nearest neighbours
grad_el1 = x(1) - x(2)*(3 - x(2)/10) + 2*x_boundaries(4) + (3 - x(1)/5)*(x(1)*(3 - x(1)/10) - 2*x(2) + 1) - 1;
grad_eln = 4*x(end) - 2*x(end-1)*(3 - x(end-1)/10) + 2*x_boundaries(end-3) + (3 - x(end)/5)*(x(end)*(3 - x(end)/10) - x(end-1) + 1) - 2;
grad_eli = 5*xi - xip1.*(3 - xip1./10) + 2*xip2 - 2*xim1.*(3 - xim1./10) + 2*xim2 + (3 - xi./5).*(xi.*(3 - xi./10) - 2*xip1 - xim1 + 1) - 3;

gradf = [grad_el1; grad_eli; grad_eln];

end