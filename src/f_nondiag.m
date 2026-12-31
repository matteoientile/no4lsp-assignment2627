function [fx] = f_nondiag(x)
% Objective function of Problem 79 with x_0 = x_(n+1) = 0
% The objective is half the sum of the squared residuals
% r_i = (3 - x_i/10)*x_i + 1 - x_(i-1) - 2*x_(i+1)

x = x(:);  % convert x into a column vector

xi   = x(2:end-1);
xip1 = x(3:end);
xim1 = x(1:end-2);

% Separate the boundary terms since the interior sum is empty for n = 2
fx1 = 0.5 * ( (3 - x(1)/10) * x(1) + 1 - 2*x(2) )^2;
fxi = 0.5 * sum( ( (3 - xi/10) .* xi + 1 - xim1 - 2*xip1 ).^2 );
fxn = 0.5 * ( (3 - x(end)/10) * x(end) + 1 - x(end-1) )^2;

fx = fx1 + fxi + fxn;
end