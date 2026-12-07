function [gradf] = gradf_nondiag(x)
% EXACT GRADIENT FOR PROBLEM 79 (Non - Diagonal Hessian)

x = x(:); % col vector
x_boundaries = [0; x; 0]; %include x0 = 0 and xn+1 = 0

xi = x(2:end-1);
xip1 = x(3:end);
xim1 = x(1:end-2);
xip2 = x_boundaries(5:end);
xim2 = x_boundaries(1:end-4);

grad_el1 = x(1) - x(2)*(3 - x(2)/10) + 2*x_boundaries(4) + (3 - x(1)/5)*(x(1)*(3 - x(1)/10) - 2*x(2) + 1) - 1;
grad_eln = 4*x(end) - 2*x(end-1)*(3 - x(end-1)/10) + 2*x_boundaries(end-3) + (3 - x(end)/5)*(x(end)*(3 - x(end)/10) - x(end-1) + 1) - 2;
grad_eli = 5*xi - xip1.*(3 - xip1./10) + 2*xip2 - 2*xim1.*(3 - xim1./10) + 2*xim2 + (3 - xi./5).*(xi.*(3 - xi./10) - 2*xip1 - xim1 + 1) - 3;

gradf = [grad_el1; grad_eli; grad_eln];

end