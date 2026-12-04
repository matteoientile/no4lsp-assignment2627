function [fx] = f_nondiag(x)
% FUNCTION HANDLE PROBLEM 79 (Non-Diagonal Hessian)
x = x(:); %column vector

xi   = x(2:end-1);
xip1 = x(3:end);
xim1 = x(1:end-2);

fx1 = 0.5 * ( (3 - x(1)/10) * x(1) + 1 - 2*x(2) )^2;
fxi = 0.5 * sum( ( (3 - xi/10) .* xi + 1 - xim1 - 2*xip1 ).^2 );
fxn = 0.5 * ( (3 - x(end)/10) * x(end) + 1 - x(end-1) )^2;

fx = fx1 + fxi + fxn;
end